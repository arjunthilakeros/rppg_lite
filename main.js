import { FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm";
let currentSqi = 0;
let currentCaptureTime = 0;
let dval = 1/30;
let lastTrendUpdateTime = 0;
let virtualTime = 0;
let isCameraSwitching = false;
const INPUT_BUFFER_SIZE = 450;
const SQI_THRESHOLD = 0.38;
const SCAN_DURATION_SECONDS = 45;
let scanTimerInterval = null;
let scanElapsedSeconds = 0;
let scanComplete = false;
const DB_NAME = "VitalMonitorDB";
const STORE_NAME = "states";
const MODEL_FILES = {
    model: './models/model.tflite',
    proj: './models/proj.tflite',
    sqi: './models/sqi_model.tflite',
    psd: './models/psd_model.tflite',
    state: './models/state.gz'
};
let currentFacingMode = 'user';
let hasBackCamera = false;
const videoElement = document.getElementById('videoInput');
const previewCanvas = document.getElementById('previewCanvas');
const previewCtx = previewCanvas.getContext('2d', { alpha: false });
const overlayCanvas = document.getElementById('overlayCanvas');
const overlayCtx = overlayCanvas.getContext('2d');

const largeStartBtn = document.getElementById('largeStartBtn');
const saveBtn = document.getElementById('saveBtn');
const saveBtnLabel = document.getElementById('saveBtnLabel');
const saveBtnSub = document.getElementById('saveBtnSub');
const scanProgressBar = document.getElementById('scan-progress-bar');
const scanStatus = document.getElementById('scan-status');

const plotCanvas = document.getElementById('plotCanvas'); 
const psdCanvas = document.getElementById('psdCanvas');
const trendCanvas = document.getElementById('trendCanvas'); 

const heatmapCanvas = document.getElementById('heatmapCanvas');
const heatmapCtx = heatmapCanvas.getContext('2d');
const trajCanvas = document.getElementById('trajCanvas');
const trajCtx = trajCanvas.getContext('2d');
const cropDisplayCanvas = document.getElementById('cropDisplayCanvas');
const cropDisplayCtx = cropDisplayCanvas.getContext('2d');
const layerBtns = document.querySelectorAll('.layer-btn');

const elHr = document.getElementById('hrVal');
const elFps = document.getElementById('fpsVal');
const elLatency = document.getElementById('latencyVal');
const elSqi = document.getElementById('sqiVal');

// HRV UI Elements
const elSdnn = document.getElementById('sdnnVal');
const elRmssd = document.getElementById('rmssdVal');
const elStress = document.getElementById('stressVal');
const elResp = document.getElementById('respVal');
const elRecTime = document.getElementById('recTimeVal');

const inferenceWorker = new Worker('./inference_worker.js');
const psdWorker = new Worker('./psd_worker.js');
const plotWorker = new Worker('./plot_worker.js');
const hrvWorker = new Worker('./hrv_worker.js');


let faceDetector = null;
let isRunning = false;
let stream = null;
let inputBuffer = new Float32Array(INPUT_BUFFER_SIZE); 
let bufferPtr = 0; 
let bufferFull = false;

let lastPsdTime = 0;
let lastHrUpdate = 0; 
let lastLatencyUpdateTime = 0;
let lastFrameTime = 0;
let frameCount = 0;
let lastFrameCount = 0;
let lastFpsTime = 0;

let bvpLog = []; 
let hrLog = [];  
let lastFaceDetectTime = 0;
let lastHrValue = 70;

// HRV and Health Metrics State
let hrvMetrics = {
    sdnn: 0,
    rmssd: 0,
    pnn50: 0,
    sd1: 0,
    sd2: 0,
    respiratoryRate: 0,
    stressLevel: 'unknown',
    stressIndex: 0,
    recordingClass: 'insufficient_data'
};

// Recording duration tracking
let recordingStartTime = 0;
let totalValidRecordingTime = 0; 

let kfX, kfY, kfW, kfH;

const dbPromise = new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = (event) => {
        const db = event.target.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
            db.createObjectStore(STORE_NAME);
        }
    };
    request.onsuccess = (event) => resolve(event.target.result);
    request.onerror = (event) => reject(event.target.error);
});

async function saveStateToDB(stateData) {
    const db = await dbPromise;
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(stateData, "lastState");
}

async function loadStateFromDB() {
    const db = await dbPromise;
    return new Promise((resolve) => {
        const tx = db.transaction(STORE_NAME, "readonly");
        const req = tx.objectStore(STORE_NAME).get("lastState");
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
    });
}

class KalmanFilter1D {
    constructor(initialValue, processNoise = 1e-2, measurementNoise = 5e-1) {
        this.x = initialValue; 
        this.p = 1.0;          
        this.q = processNoise;
        this.r = measurementNoise;
    }
    update(measurement) {
        const p_pred = this.p + this.q;
        const k = p_pred / (p_pred + this.r);
        this.x = this.x + k * (measurement - this.x);
        this.p = (1 - k) * p_pred;
        return this.x;
    }
}

class VisEngine {
    constructor() {
        this.activeLayer = 0;
        this.historyLen = 300;
        this.trajHistory = [[], [], [], [], []];
        this.currentHeatmaps = [null, null, null, null];
        this.layerRanges = [null, null, null, null]; 
        this.setupUI();
    }

    setupUI() {
        layerBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                layerBtns.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                this.activeLayer = parseInt(btn.dataset.layer);
            });
        });
    }

    update(output, value) {
        const ssmKeys = ['ssm1', 'ssm2', 'ssm3', 'ssm4', 'proj'];
        for (let i = 0; i < 5; i++) {
            const key = ssmKeys[i];
            if (output[key]) {
                const arr = output[key];
                this.pushHistory(i, arr[0], arr[1], value);
            }
        }

        const fmKeys = ['fm1', 'fm2', 'fm3', 'fm4'];
        for (let i = 0; i < 4; i++) {
            if (output[fmKeys[i]]) {
                this.currentHeatmaps[i] = output[fmKeys[i]];
            }
        }
    }

    pushHistory(layerIdx, x, y, val) {
        const hist = this.trajHistory[layerIdx];
        hist.push({ x, y, val });
        if (hist.length > this.historyLen) hist.shift();
    }

    draw() {
        let fmIdx = this.activeLayer === 4 ? 3 : this.activeLayer;
        const fmData = this.currentHeatmaps[fmIdx];
        
        heatmapCtx.clearRect(0, 0, heatmapCanvas.width, heatmapCanvas.height);
        heatmapCtx.fillStyle = "#000";
        heatmapCtx.fillRect(0,0,heatmapCanvas.width, heatmapCanvas.height);

        if (fmData) this.renderHeatmap(fmData, fmIdx);

        trajCtx.clearRect(0, 0, trajCanvas.width, trajCanvas.height);
        trajCtx.strokeStyle = "#333";
        trajCtx.lineWidth = 1;
        trajCtx.beginPath();
        trajCtx.moveTo(trajCanvas.width/2, 0); trajCtx.lineTo(trajCanvas.width/2, trajCanvas.height);
        trajCtx.moveTo(0, trajCanvas.height/2); trajCtx.lineTo(trajCanvas.width, trajCanvas.height/2);
        trajCtx.stroke();

        const hist = this.trajHistory[this.activeLayer];
        if (hist.length > 2) this.renderTrajectory(hist);
    }

    renderHeatmap(data, layerIdx) {
        const size = Math.sqrt(data.length);
        if (size % 1 !== 0) return;

        let localMin = Infinity, localMax = -Infinity;
        for(let v of data) { if(v<localMin) localMin=v; if(v>localMax) localMax=v; }

        if (!this.layerRanges[layerIdx]) {
            this.layerRanges[layerIdx] = { min: localMin, max: localMax };
        }

        const smoothRange = this.layerRanges[layerIdx];
        const alpha = 0.01; 
        
        smoothRange.min = smoothRange.min * (1 - alpha) + localMin * alpha;
        smoothRange.max = smoothRange.max * (1 - alpha) + localMax * alpha;

        const range = smoothRange.max - smoothRange.min || 1;
        const minVal = smoothRange.min;

        const imgData = heatmapCtx.createImageData(size, size);

        for (let i = 0; i < data.length; i++) {
            let norm = (data[i] - minVal) / range;
            if (norm < 0) norm = 0;
            if (norm > 1) norm = 1;
            
            const idx = i * 4;
            let r, g, b;
            if (norm < 0.25) { 
                const t = norm / 0.25; r = t * 60; g = 0; b = t * 100; 
            } else if (norm < 0.5) { 
                const t = (norm - 0.25) / 0.25; r = 60 + t * 195; g = 0; b = 100 - t * 80; 
            } else if (norm < 0.75) { 
                const t = (norm - 0.5) / 0.25; r = 255; g = t * 150; b = 20; 
            } else { 
                const t = (norm - 0.75) / 0.25; r = 255; g = 150 + t * 105; b = 20 + t * 235;
            }

            imgData.data[idx] = r; imgData.data[idx+1] = g; imgData.data[idx+2] = b; imgData.data[idx+3] = 255;
        }

        const tempC = document.createElement('canvas');
        tempC.width = size; tempC.height = size;
        const tempCtx = tempC.getContext('2d');
        tempCtx.putImageData(imgData, 0, 0);

        const destSize = Math.min(heatmapCanvas.width, heatmapCanvas.height) * 0.95;
        const dx = (heatmapCanvas.width - destSize) / 2;
        const dy = (heatmapCanvas.height - destSize) / 2;
        heatmapCtx.imageSmoothingEnabled = false;
        heatmapCtx.drawImage(tempC, dx, dy, destSize, destSize);
    }

    renderTrajectory(hist) {
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for(let p of hist) {
            if(p.x < minX) minX = p.x; if(p.x > maxX) maxX = p.x;
            if(p.y < minY) minY = p.y; if(p.y > maxY) maxY = p.y;
        }
        let rangeX = maxX - minX; let rangeY = maxY - minY;
        if (rangeX < 1e-6) rangeX = 0.001; if (rangeY < 1e-6) rangeY = 0.001;
        const padX = rangeX * 0.1; const padY = rangeY * 0.1;
        minX -= padX; maxX += padX; minY -= padY; maxY += padY;

        const scaleX = trajCanvas.width / (maxX - minX);
        const scaleY = trajCanvas.height / (maxY - minY);
        
        const toScreen = (p) => ({
            x: (p.x - minX) * scaleX,
            y: trajCanvas.height - (p.y - minY) * scaleY 
        });

        trajCtx.lineCap = 'round'; trajCtx.lineJoin = 'round'; trajCtx.lineWidth = 3;

        let p0 = toScreen(hist[0]);
        for (let i = 1; i < hist.length - 1; i++) {
            const p1 = toScreen(hist[i]);
            const p2 = toScreen(hist[i+1]);
            const val = hist[i].val;
            
            let r, g, b;
            const t = (val - (-1.5)) / (1.6 - (-1.5)); 
            if (t < 0.5) { const lt = t * 2; r = lt * 150; g = 20; b = 255 - lt * 100; } 
            else { const lt = (t - 0.5) * 2; r = 150 + lt * 105; g = 20; b = 155 - lt * 155; }
            
            r = Math.max(0,Math.min(255,r)); b = Math.max(0,Math.min(255,b));
            const alpha = Math.pow(i / hist.length, 2); 

            trajCtx.strokeStyle = `rgba(${Math.floor(r)}, ${g}, ${Math.floor(b)}, ${alpha})`;
            trajCtx.beginPath();
            const midX = (p1.x + p2.x) / 2; const midY = (p1.y + p2.y) / 2;
            trajCtx.moveTo(p0.x, p0.y);
            trajCtx.quadraticCurveTo(p1.x, p1.y, midX, midY);
            trajCtx.stroke();
            p0 = {x: midX, y: midY};
        }
    }
}

const visEngine = new VisEngine();

function updateWorkerModes() {
    const isNarrow = window.innerWidth <= 800;
    inferenceWorker.postMessage({ type: 'setMode', payload: { isLowPower: isNarrow } });
    psdWorker.postMessage({ type: 'setMode', payload: { isLowPower: isNarrow } });
}
updateWorkerModes();

async function detectCameras() {
    try {
        const tempStream = await navigator.mediaDevices.getUserMedia({ video: true });
        tempStream.getTracks().forEach(track => track.stop());

        const devices = await navigator.mediaDevices.enumerateDevices();

        hasBackCamera = devices.some(device => 
            device.kind === 'videoinput' && 
            /back|rear|environment/i.test(device.label)
        );

        if (!hasBackCamera) {
            const videoDevices = devices.filter(d => d.kind === 'videoinput');
            if (videoDevices.length > 1) {
                hasBackCamera = true; 
            }
        }
        console.log("Has back camera:", hasBackCamera);
    } catch (e) {
        console.error("Camera detection error:", e);
        hasBackCamera = true; 
    }
}

async function init() {
    largeStartBtn.innerText = "System Init...";
    
    try {
        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
        );
        try{
            faceDetector = await FaceDetector.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: "models/blaze_face_short_range.tflite",
                    delegate: "GPU" 
                },
                runningMode: "VIDEO"
            });
        } catch(err) {
            faceDetector = await FaceDetector.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: "models/blaze_face_short_range.tflite",
                    delegate: "CPU"
                },
                runningMode: "VIDEO"
            });
            console.log("FaceDetector GPU delegate not available, using CPU.");
        }

        const [modelRes, projRes, sqiRes, psdRes] = await Promise.all([
            fetch(MODEL_FILES.model),
            fetch(MODEL_FILES.proj),
            fetch(MODEL_FILES.sqi),
            fetch(MODEL_FILES.psd)
        ]);

        if (!modelRes.ok || !projRes.ok || !sqiRes.ok || !psdRes.ok) {
            throw new Error(`Fetch failed.`);
        }

        const modelBuffer = await modelRes.arrayBuffer();
        const projBuffer = await projRes.arrayBuffer();
        const sqiBuffer = await sqiRes.arrayBuffer();
        const psdBuffer = await psdRes.arrayBuffer();

        let stateJson;
        const cachedState = await loadStateFromDB();

        if (cachedState) {
            stateJson = cachedState;
        } else {
            const stateRes = await fetch(MODEL_FILES.state);
            const ds = new DecompressionStream('gzip');
            const stateStream = stateRes.body.pipeThrough(ds);
            stateJson = await new Response(stateStream).json();
        }

        inferenceWorker.onmessage = (e) => {
            if (e.data.type === 'initDone') {} 
            else if (e.data.type === 'result') handleInferenceResult(e.data.payload);
            else if (e.data.type === 'state_exported') {
                saveStateToDB(e.data.payload);
            }
        };
        inferenceWorker.postMessage({
            type: 'init',
            payload: { modelBuffer: modelBuffer, stateJson: stateJson, projBuffer: projBuffer }
        }, [modelBuffer, projBuffer]);

        psdWorker.onmessage = (e) => {
            if (e.data.type === 'initDone') {} 
            else if (e.data.type === 'result') handlePsdResult(e.data.payload);
        };
        psdWorker.postMessage({
            type: 'init',
            payload: { sqiBuffer: sqiBuffer, psdBuffer: psdBuffer }
        }, [sqiBuffer, psdBuffer]);

        // Initialize HRV Worker
        hrvWorker.onmessage = (e) => {
            if (e.data.type === 'initDone') {}
            else if (e.data.type === 'metrics') handleHrvMetrics(e.data.payload);
            else if (e.data.type === 'full_data') handleScanComplete(e.data.payload);
        };
        hrvWorker.postMessage({ type: 'init' });

        const bvpRect = plotCanvas.getBoundingClientRect();
        const psdRect = psdCanvas.getBoundingClientRect();
        const trendRect = trendCanvas.getBoundingClientRect();
        
        const dpr = window.devicePixelRatio || 1;
        plotCanvas.width = bvpRect.width * dpr; 
        plotCanvas.height = bvpRect.height * dpr;
        psdCanvas.width = psdRect.width * dpr; 
        psdCanvas.height = psdRect.height * dpr;
        trendCanvas.width = trendRect.width * dpr;
        trendCanvas.height = trendRect.height * dpr;

        const offBvp = plotCanvas.transferControlToOffscreen();
        const offPsd = psdCanvas.transferControlToOffscreen();
        const offTrend = trendCanvas.transferControlToOffscreen();

        plotWorker.postMessage({
            type: 'init',
            payload: { 
                bvpCanvas: offBvp, 
                bvpWidth: bvpRect.width, 
                bvpHeight: bvpRect.height, 
                psdCanvas: offPsd,
                psdWidth: psdRect.width,
                psdHeight: psdRect.height,
                trendCanvas: offTrend, 
                trendWidth: trendRect.width,
                trendHeight: trendRect.height,
                dpr: dpr 
            }
        }, [offBvp, offPsd, offTrend]);

        const updateCanvasSizes = () => {
             const hRect = heatmapCanvas.parentElement.getBoundingClientRect();
             heatmapCanvas.width = hRect.width; heatmapCanvas.height = hRect.height;
             const tRect = trajCanvas.parentElement.getBoundingClientRect();
             trajCanvas.width = tRect.width; trajCanvas.height = tRect.height;
             
             const cRect = cropDisplayCanvas.parentElement.getBoundingClientRect();
             cropDisplayCanvas.width = cRect.width; cropDisplayCanvas.height = cRect.height;
             const trendRect = document.getElementById('trendCanvas').getBoundingClientRect();
             const dpr = window.devicePixelRatio || 1;
             plotWorker.postMessage({
                 type: 'resize_trend',
                 payload: {
                     width: trendRect.width,
                     height: trendRect.height,
                     dpr: dpr
                 }
             });
        }
        const videoContainer = document.getElementById('video-frame');
            const isPortrait = window.innerHeight > window.innerWidth;
            if (videoElement.srcObject) {
                if (isPortrait) {
                    videoContainer.style.aspectRatio = "1 / 1";
                } else {
                    videoContainer.style.aspectRatio = "4 / 3";
                }
            }
        updateCanvasSizes();
        window.addEventListener('resize', () => {
            updateCanvasSizes();
            updateWorkerModes();
        });
        largeStartBtn.disabled = false;
        largeStartBtn.innerText = "Scan (45s)";
        largeStartBtn.addEventListener('click', startSystem);

        saveBtn.addEventListener('click', () => {
            if (!isRunning) {
                startSystem();
            }
        });

    } catch (err) {
        largeStartBtn.innerText = "Error";
        alert("Error: " + err.message);
    }
}

function handleInferenceResult(payload) {
    const { value, time, projOutput, timestamp } = payload; 
    const now = performance.now();

    if (isRunning) {
        bvpLog.push([timestamp, value]); 
    }

    plotWorker.postMessage({ type: 'bvp_data', payload: value });

    inputBuffer[bufferPtr] = value;
    bufferPtr = (bufferPtr + 1) % INPUT_BUFFER_SIZE;
    if (bufferPtr === 0) bufferFull = true;

    visEngine.update(projOutput, value);
    visEngine.draw();

    if (now - lastLatencyUpdateTime > 500) {
        elLatency.innerText = time.toFixed(1) + "ms"; 
        lastLatencyUpdateTime = now;
    }

    let orderedData;
    if (!bufferFull) {
        orderedData = new Float32Array(INPUT_BUFFER_SIZE);
        orderedData.set(inputBuffer.slice(0, bufferPtr), INPUT_BUFFER_SIZE - bufferPtr);
    } else {
        orderedData = new Float32Array(INPUT_BUFFER_SIZE);
        orderedData.set(inputBuffer.subarray(bufferPtr), 0);
        orderedData.set(inputBuffer.subarray(0, bufferPtr), INPUT_BUFFER_SIZE - bufferPtr);
    }

    psdWorker.postMessage({ type: 'run', payload: { inputData: orderedData } });
}

function handlePsdResult(payload) {
    const { sqi, hr, freq, psd, peak } = payload;
    const now = performance.now();
    
    plotWorker.postMessage({
        type: 'psd_data',
        payload: { psd, freq, peakIdx: peak }
    });

    currentSqi = sqi; 

    const timeSinceFace = performance.now() - lastFaceDetectTime;
    const hasFace = timeSinceFace < 500; 
    const isReliable = (sqi > SQI_THRESHOLD && hasFace);

    if (now - lastHrUpdate > 500) {
        elSqi.innerText = sqi.toFixed(2);
        
        if (isReliable) {
            lastHrValue = hr/30.0/dval;
            elHr.innerText = lastHrValue.toFixed(1);
            elHr.classList.add('active');
            
            // Send HR data to HRV worker
            hrvWorker.postMessage({
                type: 'hr_data',
                payload: {
                    hr: lastHrValue,
                    timestamp: now,
                    sqi: sqi,
                    isValid: true
                }
            });
        } else {
            elHr.innerText = "-";
            elHr.classList.remove('active');
        }
        lastHrUpdate = now;
    }

    tryUpdateTrend();
}

async function handleSaveData() {
    if (bvpLog.length === 0 && hrLog.length === 0) {
        alert("No data to save.");
        return;
    }

    const zip = new JSZip();

    // Raw data CSVs
    let bvpCsv = "timestamp,value\n";
    bvpLog.forEach(row => {
        bvpCsv += `${row[0]},${row[1].toFixed(6)}\n`;
    });
    zip.file("bvp.csv", bvpCsv);

    let hrCsv = "timestamp,hr,sqi\n";
    hrLog.forEach(row => {
        hrCsv += `${row[0]},${row[1].toFixed(2)},${row[2].toFixed(4)}\n`;
    });
    zip.file("hr.csv", hrCsv);

    // Generate comprehensive health report
    const healthReport = generateHealthReport();
    zip.file("health_report.json", JSON.stringify(healthReport, null, 2));
    
    // Also include a text version of the report
    if (healthReport.ai_health_report && healthReport.ai_health_report.report_text) {
        zip.file("health_report.txt", healthReport.ai_health_report.report_text);
    }

    try {
        const blob = await zip.generateAsync({ type: "blob" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        const now = new Date();
        const year = now.getFullYear();
        const month = String(now.getMonth() + 1).padStart(2, '0');
        const day = String(now.getDate()).padStart(2, '0');
        const hour = String(now.getHours()).padStart(2, '0');
        const min = String(now.getMinutes()).padStart(2, '0');
        const sec = String(now.getSeconds()).padStart(2, '0');
        const dateStr = `${year}-${month}-${day}T${hour}-${min}-${sec}`;
        a.download = `vital_monitor_data_${dateStr}.zip`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    } catch (e) {
        alert("Failed to zip data: " + e.message);
    }
}

/**
 * Generate comprehensive health report similar to rPPG project
 */
function generateHealthReport() {
    const timestamp = new Date().toISOString();
    
    // Calculate average HR and SQI
    const validHrLog = hrLog.filter(row => row[2] > 0.38);
    const avgHr = validHrLog.length > 0 
        ? validHrLog.reduce((sum, row) => sum + row[1], 0) / validHrLog.length 
        : lastHrValue;
    const avgSqi = validHrLog.length > 0 
        ? validHrLog.reduce((sum, row) => sum + row[2], 0) / validHrLog.length 
        : currentSqi;
    
    // Determine HR status
    let hrStatus = 'NORMAL';
    let hrDescription = 'Normal resting heart rate';
    if (avgHr < 60) {
        hrStatus = 'LOW';
        hrDescription = 'Bradycardia - Below normal range. This could indicate high cardiovascular fitness (if you\'re an athlete) or certain medications/medical conditions.';
    } else if (avgHr > 100) {
        hrStatus = 'HIGH';
        hrDescription = 'Tachycardia - Above normal range. May indicate stress, recent activity, or medical conditions.';
    }
    
    // Determine signal quality status
    let sqiStatus = 'POOR';
    let sqiDescription = 'The scan quality is poor. Results should be interpreted with caution.';
    if (avgSqi >= 0.7) {
        sqiStatus = 'EXCELLENT';
        sqiDescription = 'The scan quality is excellent. Results are highly reliable.';
    } else if (avgSqi >= 0.5) {
        sqiStatus = 'GOOD';
        sqiDescription = 'The scan quality is good. Results are reliable with minor variations possible.';
    } else if (avgSqi >= 0.38) {
        sqiStatus = 'FAIR';
        sqiDescription = 'The scan quality is acceptable. Results may have some variation.';
    }
    
    // HRV Analysis
    const hrvTimeDomain = {
        sdnn: hrvMetrics.sdnn,
        rmssd: hrvMetrics.rmssd,
        pnn50: hrvMetrics.pnn50,
        recording_class: hrvMetrics.recordingClass
    };
    
    // Determine HRV status
    const sdnnStatus = hrvMetrics.sdnn < 30 ? 'LOW' : hrvMetrics.sdnn > 100 ? 'HIGH' : 'NORMAL';
    const rmssdStatus = hrvMetrics.rmssd < 25 ? 'LOW' : hrvMetrics.rmssd > 50 ? 'HIGH' : 'NORMAL';
    
    // Stress Analysis
    const stressDescriptions = {
        'low': {
            title: 'RELAXED STATE - Parasympathetic Dominance',
            description: 'Your body is in a calm, recovery-focused state. Your "rest and digest" system is active. Ideal for healing, recovery, and restoration. Good sleep quality is likely.'
        },
        'moderate': {
            title: 'BALANCED STATE',
            description: 'Balanced autonomic state with healthy adaptability to stress.'
        },
        'high': {
            title: 'STRESSED STATE - Sympathetic Dominance',
            description: 'Your body is in a heightened alert state. The "fight or flight" system is active. Consider stress reduction techniques.'
        },
        'unknown': {
            title: 'UNKNOWN',
            description: 'Insufficient data to determine stress state.'
        }
    };
    
    // Respiratory Analysis
    let rrStatus = 'NORMAL';
    let rrDescription = 'Breathing rate is within healthy range.';
    if (hrvMetrics.respiratoryRate < 12) {
        rrStatus = 'LOW';
        rrDescription = 'Bradypnea - Slow breathing pattern. Practice deeper breathing exercises.';
    } else if (hrvMetrics.respiratoryRate > 20) {
        rrStatus = 'ELEVATED';
        rrDescription = 'Tachypnea - Rapid breathing pattern. May indicate anxiety, stress, or recent activity. Practice slow, controlled breathing.';
    }
    
    // Build report object
    const report = {
        timestamp: timestamp,
        vitals: {
            heart_rate: {
                value: parseFloat(avgHr.toFixed(1)),
                unit: 'BPM',
                status: hrStatus,
                description: hrDescription
            },
            signal_quality: {
                value: parseFloat(avgSqi.toFixed(2)),
                percentage: parseFloat((avgSqi * 100).toFixed(1)),
                status: sqiStatus,
                description: sqiDescription
            },
            breathing_rate: {
                value: hrvMetrics.respiratoryRate,
                unit: 'breaths/min',
                status: rrStatus,
                description: rrDescription
            }
        },
        hrv: {
            time_domain: hrvTimeDomain,
            nonlinear: {
                sd1: hrvMetrics.sd1,
                sd2: hrvMetrics.sd2
            },
            interpretation: {
                sdnn_status: sdnnStatus,
                rmssd_status: rmssdStatus,
                overall: hrvMetrics.sdnn > 50 && hrvMetrics.rmssd > 25 ? 'HEALTHY' : 
                         hrvMetrics.sdnn > 30 && hrvMetrics.rmssd > 15 ? 'MODERATE' : 'LOW_VARIABILITY'
            }
        },
        stress_analysis: {
            stress_level: hrvMetrics.stressLevel,
            stress_index: parseFloat(hrvMetrics.stressIndex.toFixed(1)),
            stress_description: stressDescriptions[hrvMetrics.stressLevel].description,
            sympathovagal_balance: hrvMetrics.sd2 > 0 ? parseFloat((hrvMetrics.sd1 / hrvMetrics.sd2).toFixed(2)) : 0
        },
        recording_info: {
            total_duration_seconds: Math.floor((Date.now() - recordingStartTime) / 1000),
            valid_recording_seconds: totalValidRecordingTime,
            samples_count: hrLog.length
        },
        ai_health_report: {
            generated_at: timestamp,
            disclaimer: "This report is AI-generated for informational purposes only. Not a substitute for professional medical advice."
        }
    };
    
    // Generate text report
    report.ai_health_report.report_text = generateTextReport(report, stressDescriptions);
    
    return report;
}

function generateTextReport(report, stressDescriptions) {
    const lines = [
        '='.repeat(60),
        'COMPREHENSIVE HEALTH ANALYSIS REPORT',
        '='.repeat(60),
        '',
        ' SIGNAL QUALITY ASSESSMENT',
        '-'.repeat(60),
        `Signal Quality: ${report.vitals.signal_quality.percentage}% - ${report.vitals.signal_quality.status}`,
        ` ${report.vitals.signal_quality.description}`,
        '',
        ' HEART RATE ANALYSIS',
        '-'.repeat(60),
        `Heart Rate: ${report.vitals.heart_rate.value} BPM`,
        `Status: ${report.vitals.heart_rate.status}`,
        report.vitals.heart_rate.description,
        '',
        ' HEART RATE VARIABILITY (HRV) ANALYSIS',
        '-'.repeat(60),
        'HRV measures the variation in time between heartbeats and reflects',
        'your autonomic nervous system\'s ability to adapt to stress.',
        '',
        `SDNN (Standard Deviation): ${report.hrv.time_domain.sdnn.toFixed(1)} ms`,
        `  Status: ${report.hrv.interpretation.sdnn_status} - ${getSDNNDescription(report.hrv.interpretation.sdnn_status)}`,
        '',
        `RMSSD (Parasympathetic Activity): ${report.hrv.time_domain.rmssd.toFixed(1)} ms`,
        `  Status: ${report.hrv.interpretation.rmssd_status} - ${getRMSSDDescription(report.hrv.interpretation.rmssd_status)}`,
        '',
        `pNN50 (Beat-to-Beat Variability): ${report.hrv.time_domain.pnn50.toFixed(1)}%`,
        `  Recording Class: ${report.hrv.time_domain.recording_class}`,
        '',
        ' NONLINEAR HRV METRICS',
        '-'.repeat(60),
        `SD1 (Short-term variability): ${report.hrv.nonlinear.sd1.toFixed(1)} ms`,
        `SD2 (Long-term variability): ${report.hrv.nonlinear.sd2.toFixed(1)} ms`,
        `SD1/SD2 Ratio: ${report.stress_analysis.sympathovagal_balance}`,
        '',
        ' STRESS & AUTONOMIC BALANCE ANALYSIS',
        '-'.repeat(60),
        `Stress Level: ${report.stress_analysis.stress_level.toUpperCase()}`,
        `Stress Index: ${report.stress_analysis.stress_index}`,
        `Sympathovagal Balance: ${report.stress_analysis.sympathovagal_balance}`,
        '',
        stressDescriptions[report.stress_analysis.stress_level].title,
        report.stress_analysis.stress_description,
        '',
        ' RESPIRATORY ANALYSIS',
        '-'.repeat(60),
        `Breathing Rate: ${report.vitals.breathing_rate.value} breaths/minute`,
        `Status: ${report.vitals.breathing_rate.status}`,
        report.vitals.breathing_rate.description,
        '',
        ' OVERALL HEALTH INTERPRETATION',
        '-'.repeat(60),
    ];
    
    // Add positive indicators
    const positiveIndicators = [];
    const attentionAreas = [];
    
    if (report.vitals.signal_quality.percentage >= 50) positiveIndicators.push('Good signal quality');
    else attentionAreas.push('Signal quality could be improved');
    
    if (report.vitals.heart_rate.status === 'NORMAL') positiveIndicators.push('Heart rate within normal range');
    else attentionAreas.push(`Heart rate ${report.vitals.heart_rate.status.toLowerCase()}`);
    
    if (report.hrv.interpretation.overall === 'HEALTHY') positiveIndicators.push('Healthy HRV indicates good autonomic balance');
    else if (report.hrv.interpretation.overall === 'LOW_VARIABILITY') attentionAreas.push('Lower HRV may indicate stress or fatigue');
    
    if (report.stress_analysis.stress_level === 'low') positiveIndicators.push('Low stress levels');
    else if (report.stress_analysis.stress_level === 'high') attentionAreas.push('Elevated stress detected');
    
    if (positiveIndicators.length > 0) {
        lines.push(' Positive Indicators:');
        positiveIndicators.forEach(pi => lines.push(`   ✓ ${pi}`));
        lines.push('');
    }
    
    if (attentionAreas.length > 0) {
        lines.push(' Areas for Attention:');
        attentionAreas.forEach(aa => lines.push(`   ! ${aa}`));
        lines.push('');
    }
    
    lines.push(' RECOMMENDATIONS:');
    lines.push('   • Regular stress management practices');
    lines.push('   • Adequate sleep (7-9 hours per night)');
    lines.push('   • Regular physical activity');
    lines.push('   • Balanced nutrition and hydration');
    lines.push('');
    lines.push('='.repeat(60));
    lines.push('DISCLAIMER: This report is for informational purposes only and');
    lines.push('should not replace professional medical advice. Consult a healthcare');
    lines.push('provider for medical concerns or before making health decisions.');
    lines.push('='.repeat(60));
    
    return lines.join('\n');
}

function getSDNNDescription(status) {
    const descriptions = {
        'LOW': 'Reduced overall HRV - may indicate stress or fatigue',
        'NORMAL': 'Healthy HRV variability',
        'HIGH': 'Excellent HRV - good autonomic flexibility'
    };
    return descriptions[status] || '';
}

function getRMSSDDescription(status) {
    const descriptions = {
        'LOW': 'Reduced parasympathetic activity - consider relaxation',
        'NORMAL': 'Good parasympathetic tone',
        'HIGH': 'Strong parasympathetic activity - excellent recovery state'
    };
    return descriptions[status] || '';
}

async function startSystem() {
    if (isCameraSwitching) return;
    isCameraSwitching = true;
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        videoElement.srcObject = null;
        await new Promise(resolve => setTimeout(resolve, 500));
        currentFacingMode = (currentFacingMode === 'user') ? 'environment' : 'user';
    }
    try {
        largeStartBtn.style.display = 'none'; 

        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: currentFacingMode,
                width: { ideal: 640 },
                height: { ideal: 480 },
                frameRate: { ideal: 30 }
            },
            audio: false
        });
        stream.facingMode = currentFacingMode;
        if (!isRunning) {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoDevices = devices.filter(d => d.kind === 'videoinput');
            hasBackCamera = videoDevices.length > 1 || videoDevices.some(device => 
                /back|rear|environment/i.test(device.label)
            );
            console.log("hasBackCamera", hasBackCamera);
        }

        videoElement.srcObject = stream;
        await videoElement.play();

        const vw = videoElement.videoWidth;
        const vh = videoElement.videoHeight;
        const videoContainer = document.getElementById('video-frame');
        const isPortrait = window.innerHeight > window.innerWidth;

        if (isPortrait) {
            videoContainer.style.aspectRatio = "1 / 1";
        } else {
            videoContainer.style.aspectRatio = `${vw} / ${vh}`;
        }
        previewCanvas.width = vw;
        previewCanvas.height = vh;
        overlayCanvas.width = vw;
        overlayCanvas.height = vh;
        if (!isRunning) {
            isRunning = true;
            bvpLog = [];
            hrLog = [];
            lastHrValue = 60;
            recordingStartTime = Date.now();
            totalValidRecordingTime = 0;
            scanElapsedSeconds = 0;
            scanComplete = false;

            // Reset HRV worker
            hrvWorker.postMessage({ type: 'reset' });

            // Start 45-second scan countdown
            startScanTimer();

            lastFrameTime = performance.now();
            lastFpsTime = lastFrameTime;
            frameCount = 0;
            tick();
        }else{
            if(currentCaptureTime>0){
                currentCaptureTime = Date.now()-dval*1000;
            }
        }

    } catch (err) {
        largeStartBtn.style.display = 'block'; 
    } finally {
        isCameraSwitching = false;
    }
}

const TARGET_FPS = 30;
const FRAME_INTERVAL = 1000 / TARGET_FPS;

function tick() {
    if (!isRunning) return;
    const now = performance.now();
    const elapsed = now - lastFrameTime;

    if (elapsed >= FRAME_INTERVAL) {
        lastFrameTime = now - (elapsed % FRAME_INTERVAL);
        
        frameCount++;
        // Frame counter removed
        if (frameCount % 30 === 0) {
            elFps.innerText = (30/(now - lastFpsTime)*1000).toFixed(1);
            lastFrameCount = frameCount;
            lastFpsTime = now;
        }

        if (frameCount % 60 === 0) {
            inferenceWorker.postMessage({ type: 'export_state' });
        }

        processFrame();
    }
    requestAnimationFrame(tick);
}

const cropCanvas = document.createElement('canvas');
cropCanvas.width = 36;
cropCanvas.height = 36;
const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

function processFrame() {
    if (videoElement.readyState < 2) return;

    const captureTime = Date.now();

    if (currentCaptureTime>0){
        dval = dval*0.997 + 0.003*(captureTime - currentCaptureTime) / 1000;
        virtualTime += dval*1000;
        virtualTime = virtualTime*0.997 + 0.003*captureTime;
    }else{
        currentCaptureTime = captureTime;
        virtualTime = currentCaptureTime;
    }

    previewCtx.drawImage(videoElement, 0, 0, previewCanvas.width, previewCanvas.height);
    const detections = faceDetector.detectForVideo(videoElement, performance.now());
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    if (detections.detections.length > 0) {
        lastFaceDetectTime = performance.now(); 

        const det = detections.detections[0];
        let { originX, originY, width, height } = det.boundingBox;

        if (!kfX) {
            kfX = new KalmanFilter1D(originX); kfY = new KalmanFilter1D(originY);
            kfW = new KalmanFilter1D(width); kfH = new KalmanFilter1D(height);
        } else {
            originX = kfX.update(originX); originY = kfY.update(originY);
            width = kfW.update(width); height = kfH.update(height);
        }

        height *= 1.2;
        originY -= height * 0.2; 

        overlayCtx.strokeStyle = "#ff0000be"; 
        overlayCtx.lineWidth = 2;
        overlayCtx.strokeRect(originX, originY, width, height);

        const sx = Math.max(0, originX);
        const sy = Math.max(0, originY);
        const sw = Math.min(width, previewCanvas.width - sx);
        const sh = Math.min(height, previewCanvas.height - sy);

        if (sw > 0 && sh > 0) {
            cropCtx.drawImage(previewCanvas, sx, sy, sw, sh, 0, 0, 36, 36);
            
            cropDisplayCtx.fillStyle = '#000';
            cropDisplayCtx.fillRect(0, 0, cropDisplayCanvas.width, cropDisplayCanvas.height);
            cropDisplayCtx.imageSmoothingEnabled = false;
            const minDim = Math.min(cropDisplayCanvas.width, cropDisplayCanvas.height) * 0.95;
            const cx = (cropDisplayCanvas.width - minDim) / 2;
            const cy = (cropDisplayCanvas.height - minDim) / 2;
            cropDisplayCtx.drawImage(cropCanvas, cx, cy, minDim, minDim);

            const imgData = cropCtx.getImageData(0, 0, 36, 36);
            const inputFloat32 = new Float32Array(36 * 36 * 3);
            for (let i = 0; i < imgData.data.length; i += 4) {
                const idx = i / 4;
                inputFloat32[idx * 3] = imgData.data[i] / 255.0;
                inputFloat32[idx * 3 + 1] = imgData.data[i+1] / 255.0;
                inputFloat32[idx * 3 + 2] = imgData.data[i+2] / 255.0;
            }
            inferenceWorker.postMessage({ 
                type: 'run', 
                payload: { imgData: inputFloat32, dtVal: dval, timestamp: virtualTime } 
            }, [inputFloat32.buffer]);
        }
    } else {
        plotWorker.postMessage({ type: 'bvp_data', payload: 0 });
        elHr.innerText = "-";
        elHr.classList.remove('active');
        currentSqi = 0;
        tryUpdateTrend();
    }
    currentCaptureTime = captureTime;
}

function handleHrvMetrics(metrics) {
    hrvMetrics = metrics;
    
    // Update UI
    if (elSdnn) elSdnn.innerText = metrics.sdnn > 0 ? metrics.sdnn.toFixed(1) : '--';
    if (elRmssd) elRmssd.innerText = metrics.rmssd > 0 ? metrics.rmssd.toFixed(1) : '--';
    if (elResp) elResp.innerText = metrics.respiratoryRate > 0 ? metrics.respiratoryRate.toString() : '--';
    
    if (elStress) {
        if (metrics.stressLevel === 'unknown') {
            elStress.innerText = '--';
            elStress.className = 'stat-val';
        } else {
            elStress.innerText = metrics.stressLevel.toUpperCase();
            elStress.className = 'stat-val stress-' + metrics.stressLevel;
        }
    }
}

function formatDuration(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

// ─── 45-second Scan Timer ───────────────────────────────────────

function startScanTimer() {
    scanElapsedSeconds = 0;
    scanComplete = false;

    // Show scan UI
    if (scanProgressBar) { scanProgressBar.style.width = '0%'; scanProgressBar.style.display = 'block'; }
    if (scanStatus) { scanStatus.style.display = 'block'; scanStatus.innerText = `Scanning... ${SCAN_DURATION_SECONDS}s`; }
    if (saveBtnLabel) saveBtnLabel.innerText = '0:45';
    if (saveBtnSub) saveBtnSub.innerText = 'scanning';

    if (scanTimerInterval) clearInterval(scanTimerInterval);
    scanTimerInterval = setInterval(() => {
        scanElapsedSeconds++;
        const remaining = SCAN_DURATION_SECONDS - scanElapsedSeconds;
        const pct = (scanElapsedSeconds / SCAN_DURATION_SECONDS) * 100;

        if (elRecTime) {
            elRecTime.innerText = `0:${remaining.toString().padStart(2, '0')}`;
        }
        if (scanProgressBar) scanProgressBar.style.width = pct + '%';
        if (scanStatus) scanStatus.innerText = `Scanning... ${remaining}s`;
        if (saveBtnLabel) saveBtnLabel.innerText = `0:${remaining.toString().padStart(2, '0')}`;

        if (scanElapsedSeconds >= SCAN_DURATION_SECONDS) {
            finishScan();
        }
    }, 1000);
}

function stopScanTimer() {
    if (scanTimerInterval) {
        clearInterval(scanTimerInterval);
        scanTimerInterval = null;
    }
}

function finishScan() {
    if (scanComplete) return;
    scanComplete = true;
    stopScanTimer();

    // Request full data from HRV worker (triggers handleScanComplete via message)
    hrvWorker.postMessage({ type: 'get_full_data' });
}

function stopCamera() {
    isRunning = false;
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    if (videoElement) {
        videoElement.pause();
        videoElement.srcObject = null;
    }
    currentCaptureTime = 0;
    if (scanProgressBar) { scanProgressBar.style.width = '100%'; scanProgressBar.style.background = '#ffcc00'; }
    if (scanStatus) scanStatus.innerText = 'Generating report...';
    if (saveBtnLabel) saveBtnLabel.innerText = 'WAIT';
    if (saveBtnSub) saveBtnSub.innerText = '...';
}

async function handleScanComplete(fullData) {
    // Stop camera
    stopCamera();

    const { metrics, rr_intervals, respiratory } = fullData;

    // Calculate average HR & SQI from logs
    const validHrLog = hrLog.filter(row => row[2] > SQI_THRESHOLD);
    const avgHr = validHrLog.length > 0
        ? validHrLog.reduce((sum, row) => sum + row[1], 0) / validHrLog.length
        : lastHrValue;
    const avgSqi = validHrLog.length > 0
        ? validHrLog.reduce((sum, row) => sum + row[2], 0) / validHrLog.length
        : currentSqi;

    // Statuses
    const hrStatus = avgHr < 60 ? 'LOW' : avgHr > 100 ? 'HIGH' : 'NORMAL';
    const sqiStatus = avgSqi >= 0.7 ? 'EXCELLENT' : avgSqi >= 0.5 ? 'GOOD' : avgSqi >= 0.38 ? 'FAIR' : 'POOR';
    const rrStatus = respiratory.breathing_rate_mean < 12 ? 'LOW' : respiratory.breathing_rate_mean > 20 ? 'HIGH' : 'NORMAL';
    const sdnnStatus = metrics.sdnn < 30 ? 'LOW' : metrics.sdnn > 100 ? 'HIGH' : 'NORMAL';
    const rmssdStatus = metrics.rmssd < 25 ? 'LOW' : metrics.rmssd > 50 ? 'HIGH' : 'NORMAL';
    const pnn50Status = metrics.pnn50 < 3 ? 'LOW' : metrics.pnn50 > 25 ? 'HIGH' : 'NORMAL';

    const now = new Date();
    const pad2 = n => n.toString().padStart(2, '0');
    const tsReadable = `${now.getFullYear()}-${pad2(now.getMonth()+1)}-${pad2(now.getDate())} ${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;

    // Sympathovagal balance
    const svBalance = (metrics.sdnn > 0 && metrics.rmssd > 0)
        ? parseFloat((Math.log(metrics.sdnn) / Math.log(metrics.rmssd)).toFixed(3))
        : 0;

    const stressDescMap = {
        low: 'Relaxed state, parasympathetic dominance',
        moderate: 'Balanced autonomic state',
        high: 'Stressed state, sympathetic dominance',
        unknown: 'Insufficient data'
    };

    // Build report matching sample JSON format
    const report = {
        metadata: {
            timestamp: tsReadable,
            timestamp_iso: now.toISOString(),
            scan_duration_seconds: SCAN_DURATION_SECONDS,
            model: 'FacePhys.rlap',
            version: '1.0'
        },
        vitals: {
            heart_rate: {
                value: parseFloat(avgHr.toFixed(1)),
                unit: 'BPM',
                status: hrStatus
            },
            signal_quality: {
                value: parseFloat(avgSqi.toFixed(3)),
                percentage: parseFloat((avgSqi * 100).toFixed(1)),
                status: sqiStatus
            },
            breathing_rate: {
                value: respiratory.breathing_rate_mean,
                unit: 'breaths/min',
                status: rrStatus
            }
        },
        hrv: {
            time_domain: {
                sdnn: { value: parseFloat(metrics.sdnn.toFixed(1)), unit: 'ms', status: sdnnStatus },
                rmssd: { value: parseFloat(metrics.rmssd.toFixed(1)), unit: 'ms', status: rmssdStatus },
                pnn50: { value: parseFloat(metrics.pnn50.toFixed(1)), unit: '%', status: pnn50Status }
            },
            nonlinear: {},
            respiratory: {
                breathing_rate_mean: { value: respiratory.breathing_rate_mean, unit: 'breaths/min' },
                breathing_rate_sd: { value: respiratory.breathing_rate_sd, unit: 'breaths/min' },
                breathing_rate_cv: respiratory.breathing_rate_cv,
                stability: respiratory.stability,
                breath_cycles_detected: respiratory.breath_cycles_detected
            },
            rr_intervals: {
                count: rr_intervals.length,
                values: rr_intervals.map(v => parseFloat(v.toFixed(7))),
                unit: 'seconds'
            }
        },
        stress_analysis: {
            sympathovagal_balance: {
                value: svBalance,
                description: 'ln(SDNN) / ln(RMSSD) ratio'
            },
            stress_level: metrics.stressLevel,
            stress_description: stressDescMap[metrics.stressLevel] || 'Unknown',
            components: {
                sdnn: parseFloat(metrics.sdnn.toFixed(1)),
                rmssd: parseFloat(metrics.rmssd.toFixed(1))
            }
        },
        advanced_metrics: {
            ultra_short_hrv: {
                sdnn: parseFloat(metrics.sdnn.toFixed(1)),
                rmssd: parseFloat(metrics.rmssd.toFixed(1)),
                pnn50: parseFloat(metrics.pnn50.toFixed(1)),
                recording_class: metrics.recordingClass
            }
        },
        ai_health_report: {
            generated_at: now.toISOString(),
            report_text: '',
            disclaimer: 'This report is AI-generated for informational purposes only. Not a substitute for professional medical advice.'
        }
    };

    // Generate AI report text via OpenAI API
    try {
        const aiText = await generateAIReport(report);
        report.ai_health_report.report_text = aiText;
    } catch (err) {
        console.error('AI report generation failed, using local fallback:', err);
        report.ai_health_report.report_text = generateLocalReportText(report);
    }

    // Auto-download the JSON report
    downloadReport(report);
}

async function loadApiKey() {
    try {
        const res = await fetch('./.env');
        if (!res.ok) throw new Error('No .env file');
        const text = await res.text();
        const match = text.match(/OPENAI_API_KEY\s*=\s*(.+)/);
        if (match) return match[1].trim();
    } catch (e) {}
    return null;
}

async function generateAIReport(report) {
    const apiKey = await loadApiKey();
    if (!apiKey) throw new Error('No API key found');

    const prompt = `You are a health analysis AI. Based on the following rPPG scan data, generate a comprehensive health analysis report. Use section headers with emoji icons and clear formatting. Include sections for: Signal Quality Assessment, Heart Rate Analysis, HRV Analysis (SDNN, RMSSD, pNN50), Stress & Autonomic Balance, Respiratory Analysis, and Overall Health Interpretation with positive indicators and areas for attention. End with recommendations and a disclaimer.

Scan Data:
- Heart Rate: ${report.vitals.heart_rate.value} BPM (${report.vitals.heart_rate.status})
- Signal Quality: ${report.vitals.signal_quality.percentage}% (${report.vitals.signal_quality.status})
- Breathing Rate: ${report.vitals.breathing_rate.value} breaths/min (${report.vitals.breathing_rate.status})
- SDNN: ${report.hrv.time_domain.sdnn.value} ms (${report.hrv.time_domain.sdnn.status})
- RMSSD: ${report.hrv.time_domain.rmssd.value} ms (${report.hrv.time_domain.rmssd.status})
- pNN50: ${report.hrv.time_domain.pnn50.value}% (${report.hrv.time_domain.pnn50.status})
- Stress Level: ${report.stress_analysis.stress_level}
- Sympathovagal Balance: ${report.stress_analysis.sympathovagal_balance.value}
- Scan Duration: ${report.metadata.scan_duration_seconds} seconds
- RR Intervals Count: ${report.hrv.rr_intervals.count}

Generate a detailed plain-text report (no markdown). Use = and - for section separators. Use unicode symbols like checkmarks and bullets.`;

    const response = await fetch('https://api.openai.com/v1/chat/completions', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${apiKey}`
        },
        body: JSON.stringify({
            model: 'gpt-4o-mini',
            messages: [{ role: 'user', content: prompt }],
            max_tokens: 2000,
            temperature: 0.7
        })
    });

    if (!response.ok) {
        const errBody = await response.text();
        throw new Error(`OpenAI API error: ${response.status} ${errBody}`);
    }

    const data = await response.json();
    return data.choices[0].message.content;
}

function generateLocalReportText(report) {
    const lines = [
        '='.repeat(60),
        'COMPREHENSIVE HEALTH ANALYSIS REPORT',
        '='.repeat(60),
        '',
        'SIGNAL QUALITY ASSESSMENT',
        '-'.repeat(60),
        `Signal Quality: ${report.vitals.signal_quality.percentage}% - ${report.vitals.signal_quality.status}`,
        '',
        'HEART RATE ANALYSIS',
        '-'.repeat(60),
        `Heart Rate: ${report.vitals.heart_rate.value} BPM`,
        `Status: ${report.vitals.heart_rate.status}`,
        '',
        'HRV ANALYSIS',
        '-'.repeat(60),
        `SDNN: ${report.hrv.time_domain.sdnn.value} ms (${report.hrv.time_domain.sdnn.status})`,
        `RMSSD: ${report.hrv.time_domain.rmssd.value} ms (${report.hrv.time_domain.rmssd.status})`,
        `pNN50: ${report.hrv.time_domain.pnn50.value}% (${report.hrv.time_domain.pnn50.status})`,
        '',
        'STRESS & AUTONOMIC BALANCE',
        '-'.repeat(60),
        `Stress Level: ${report.stress_analysis.stress_level.toUpperCase()}`,
        `Sympathovagal Balance: ${report.stress_analysis.sympathovagal_balance.value}`,
        report.stress_analysis.stress_description,
        '',
        'RESPIRATORY ANALYSIS',
        '-'.repeat(60),
        `Breathing Rate: ${report.vitals.breathing_rate.value} breaths/min (${report.vitals.breathing_rate.status})`,
        '',
        '='.repeat(60),
        'DISCLAIMER: For informational purposes only.',
        '='.repeat(60)
    ];
    return lines.join('\n');
}

function downloadReport(report) {
    const json = JSON.stringify(report, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const now = new Date();
    const pad2 = n => n.toString().padStart(2, '0');
    const dateStr = `${now.getFullYear()}${pad2(now.getMonth()+1)}${pad2(now.getDate())}_${pad2(now.getHours())}${pad2(now.getMinutes())}${pad2(now.getSeconds())}`;
    a.download = `scan_output_merppg_${dateStr}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    // Reset UI to ready state
    if (scanProgressBar) { scanProgressBar.style.width = '0%'; scanProgressBar.style.display = 'none'; scanProgressBar.style.background = '#00ff00'; }
    if (scanStatus) { scanStatus.innerText = 'Done!'; setTimeout(() => { scanStatus.style.display = 'none'; }, 2000); }
    if (elRecTime) elRecTime.innerText = 'DONE';
    if (saveBtnLabel) saveBtnLabel.innerText = 'SCAN';
    if (saveBtnSub) saveBtnSub.innerText = '45s';

    // Show start button again for next scan
    largeStartBtn.style.display = 'block';
    largeStartBtn.innerText = 'Scan Again';
    largeStartBtn.disabled = false;
}

function tryUpdateTrend() {
    const now = Date.now();
    
    if (now - lastTrendUpdateTime < 1000) {
        return;
    }
    lastTrendUpdateTime = now;

    if (isRunning) {
        hrLog.push([now, lastHrValue, currentSqi]);

        // Update valid recording time counter (used internally)
        if (currentSqi > SQI_THRESHOLD) {
            totalValidRecordingTime++;
        }
        // Countdown display is handled by scanTimer, no override here
    }

    const timeSinceFace = performance.now() - lastFaceDetectTime;
    const hasFace = timeSinceFace < 500;
    const isValid = hasFace && (currentSqi > SQI_THRESHOLD);

    plotWorker.postMessage({
        type: 'trend_data',
        payload: { 
            hr: lastHrValue, 
            valid: isValid 
        }
    });
    const videoContainer = document.getElementById('video-frame');
    videoContainer.style.cursor = 'default';

    videoContainer.addEventListener('click', () => {
        if (!isRunning || !hasBackCamera) return;
        startSystem();
    });
}

init();

document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === 'hidden') {
        if (isRunning) {
            stopScanTimer();
            stopCamera();
        }
    }
});