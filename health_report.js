/**
 * Health Report Generator
 * 
 * Generates comprehensive AI health analysis reports based on rPPG data
 * Includes interpretations of HR, HRV, stress, and respiratory metrics
 */

class HealthReportGenerator {
    constructor() {
        this.disclaimer = "This report is AI-generated for informational purposes only. Not a substitute for professional medical advice.";
    }

    /**
     * Generate complete health report
     * @param {Object} data - Vital signs and HRV data
     * @returns {Object} Structured health report
     */
    generateReport(data) {
        const {
            heartRate,
            signalQuality,
            hrv,
            stress,
            respiratoryRate,
            recordingDuration,
            timestamp
        } = data;

        const report = {
            generated_at: timestamp || new Date().toISOString(),
            vitals: this.analyzeVitals(heartRate, signalQuality, respiratoryRate),
            hrv: this.analyzeHRV(hrv),
            stress_analysis: this.analyzeStress(stress, hrv),
            respiratory: this.analyzeRespiratory(respiratoryRate),
            overall: this.generateOverallAssessment(heartRate, hrv, stress, respiratoryRate, signalQuality),
            report_text: '',
            disclaimer: this.disclaimer
        };

        report.report_text = this.generateTextReport(report);
        
        return report;
    }

    /**
     * Analyze vital signs
     */
    analyzeVitals(hr, sqi, rr) {
        // Heart rate analysis
        let hrStatus = 'NORMAL';
        let hrDescription = 'Normal resting heart rate';
        
        if (hr < 60) {
            hrStatus = 'LOW';
            hrDescription = 'Bradycardia - Below normal range';
        } else if (hr > 100) {
            hrStatus = 'HIGH';
            hrDescription = 'Tachycardia - Above normal range';
        }

        // Signal quality
        let sqiStatus = 'POOR';
        if (sqi >= 0.7) sqiStatus = 'EXCELLENT';
        else if (sqi >= 0.5) sqiStatus = 'GOOD';
        else if (sqi >= 0.38) sqiStatus = 'FAIR';

        // Respiratory rate
        let rrStatus = 'NORMAL';
        let rrDescription = 'Normal breathing rate';
        
        if (rr < 12) {
            rrStatus = 'LOW';
            rrDescription = 'Bradypnea - Slow breathing';
        } else if (rr > 20) {
            rrStatus = 'ELEVATED';
            rrDescription = 'Tachypnea - Rapid breathing';
        }

        return {
            heart_rate: {
                value: hr,
                unit: 'BPM',
                status: hrStatus,
                description: hrDescription
            },
            signal_quality: {
                value: sqi,
                percentage: Math.round(sqi * 100),
                status: sqiStatus
            },
            breathing_rate: {
                value: rr,
                unit: 'breaths/min',
                status: rrStatus,
                description: rrDescription
            }
        };
    }

    /**
     * Analyze HRV metrics
     */
    analyzeHRV(hrv) {
        if (!hrv) {
            return {
                status: 'INSUFFICIENT_DATA',
                message: 'Not enough data for HRV analysis'
            };
        }

        const { sdnn, rmssd, pnn50, sd1, sd2, recordingClass } = hrv;

        // SDNN interpretation (normal: 50-100ms for short-term)
        let sdnnStatus = 'NORMAL';
        if (sdnn < 30) sdnnStatus = 'LOW';
        else if (sdnn > 100) sdnnStatus = 'HIGH';

        // RMSSD interpretation (normal: 25-50ms)
        let rmssdStatus = 'NORMAL';
        if (rmssd < 25) rmssdStatus = 'LOW';
        else if (rmssd > 50) rmssdStatus = 'HIGH';

        // pNN50 interpretation (normal: 5-15%)
        let pnn50Status = 'NORMAL';
        if (pnn50 < 3) pnn50Status = 'LOW';
        else if (pnn50 > 25) pnn50Status = 'HIGH';

        return {
            time_domain: {
                sdnn: { value: sdnn, unit: 'ms', status: sdnnStatus },
                rmssd: { value: rmssd, unit: 'ms', status: rmssdStatus },
                pnn50: { value: pnn50, unit: '%', status: pnn50Status }
            },
            nonlinear: {
                sd1: { value: sd1, unit: 'ms' },
                sd2: { value: sd2, unit: 'ms' },
                sd1_sd2_ratio: sd2 > 0 ? (sd1 / sd2).toFixed(2) : 0
            },
            recording_class: recordingClass,
            overall_status: this.getHRVOverallStatus(sdnn, rmssd)
        };
    }

    /**
     * Get overall HRV status
     */
    getHRVOverallStatus(sdnn, rmssd) {
        if (sdnn > 50 && rmssd > 25) return 'HEALTHY';
        if (sdnn > 30 && rmssd > 15) return 'MODERATE';
        return 'LOW_VARIABILITY';
    }

    /**
     * Analyze stress levels
     */
    analyzeStress(stress, hrv) {
        if (!stress) {
            return {
                level: 'unknown',
                description: 'Insufficient data'
            };
        }

        const { stressLevel, stressIndex } = stress;
        
        let description = '';
        let recommendations = [];

        switch (stressLevel) {
            case 'low':
                description = 'RELAXED STATE - Parasympathetic Dominance. Your body is in a calm, recovery-focused state.';
                recommendations = [
                    'Maintain current relaxation practices',
                    'Good sleep quality is likely',
                    'Ideal state for healing and restoration'
                ];
                break;
            case 'moderate':
                description = 'BALANCED STATE - Normal autonomic function. Moderate stress with healthy adaptability.';
                recommendations = [
                    'Continue stress management practices',
                    'Practice deep breathing exercises',
                    'Maintain regular physical activity'
                ];
                break;
            case 'high':
                description = 'STRESSED STATE - Sympathetic Dominance. Your body is in a heightened alert state.';
                recommendations = [
                    'Practice meditation or mindfulness',
                    'Take regular breaks from work',
                    'Consider calming activities',
                    'Ensure adequate sleep'
                ];
                break;
            default:
                description = 'Unable to determine stress state.';
        }

        return {
            level: stressLevel,
            stress_index: stressIndex,
            description: description,
            recommendations: recommendations
        };
    }

    /**
     * Analyze respiratory metrics
     */
    analyzeRespiratory(rr) {
        let status = 'NORMAL';
        let stability = 'STABLE';
        let recommendations = [];

        if (rr < 12) {
            status = 'LOW';
            recommendations.push('Practice deeper breathing exercises');
        } else if (rr > 20) {
            status = 'ELEVATED';
            recommendations.push('Practice slow, controlled breathing');
            recommendations.push('May indicate anxiety or stress');
        }

        if (rr >= 12 && rr <= 20) {
            recommendations.push('Breathing rate is within healthy range');
        }

        return {
            rate: { value: rr, unit: 'breaths/min', status },
            stability,
            recommendations
        };
    }

    /**
     * Generate overall health assessment
     */
    generateOverallAssessment(hr, hrv, stress, rr, sqi) {
        const positiveIndicators = [];
        const attentionAreas = [];
        const recommendations = [];

        // Signal quality check
        if (sqi >= 0.5) {
            positiveIndicators.push('Good signal quality');
        } else {
            attentionAreas.push('Signal quality could be improved');
            recommendations.push('Ensure good lighting and face positioning');
        }

        // Heart rate check
        if (hr >= 60 && hr <= 100) {
            positiveIndicators.push('Heart rate within normal range');
        } else {
            attentionAreas.push('Heart rate outside normal range');
            if (hr < 60) recommendations.push('Low HR may indicate high fitness or medical condition');
            if (hr > 100) recommendations.push('Elevated HR - consider rest and relaxation');
        }

        // HRV check
        if (hrv && hrv.rmssd > 25) {
            positiveIndicators.push('Healthy HRV indicates good autonomic balance');
        } else if (hrv) {
            attentionAreas.push('Lower HRV may indicate stress or fatigue');
            recommendations.push('Focus on stress reduction techniques');
        }

        // Stress check
        if (stress && stress.stressLevel === 'low') {
            positiveIndicators.push('Low stress levels');
        } else if (stress && stress.stressLevel === 'high') {
            attentionAreas.push('Elevated stress detected');
            recommendations.push('Practice regular stress management');
        }

        // Respiratory check
        if (rr >= 12 && rr <= 20) {
            positiveIndicators.push('Normal respiratory rate');
        } else {
            attentionAreas.push('Respiratory rate outside normal range');
        }

        // General recommendations
        recommendations.push('Regular stress management practices');
        recommendations.push('Adequate sleep (7-9 hours per night)');
        recommendations.push('Regular physical activity');
        recommendations.push('Balanced nutrition and hydration');

        return {
            positive_indicators: positiveIndicators,
            attention_areas: attentionAreas,
            recommendations: [...new Set(recommendations)] // Remove duplicates
        };
    }

    /**
     * Generate formatted text report
     */
    generateTextReport(report) {
        const lines = [
            '='.repeat(60),
            'COMPREHENSIVE HEALTH ANALYSIS REPORT',
            '='.repeat(60),
            '',
            ' SIGNAL QUALITY ASSESSMENT',
            '-'.repeat(60),
            `Signal Quality: ${report.vitals.signal_quality.percentage}% - ${report.vitals.signal_quality.status}`,
            this.getSignalQualityDescription(report.vitals.signal_quality.percentage),
            '',
            ' HEART RATE ANALYSIS',
            '-'.repeat(60),
            `Heart Rate: ${report.vitals.heart_rate.value.toFixed(1)} BPM`,
            `Status: ${report.vitals.heart_rate.status}`,
            report.vitals.heart_rate.description,
            '',
            ' HEART RATE VARIABILITY (HRV) ANALYSIS',
            '-'.repeat(60),
            'HRV measures the variation in time between heartbeats and reflects',
            'your autonomic nervous system\'s ability to adapt to stress.',
            ''
        ];

        if (report.hrv.time_domain) {
            lines.push(`SDNN (Standard Deviation): ${report.hrv.time_domain.sdnn.value.toFixed(1)} ms`);
            lines.push(`  Status: ${report.hrv.time_domain.sdnn.status} - ${this.getSDNNDescription(report.hrv.time_domain.sdnn.status)}`);
            lines.push('');
            lines.push(`RMSSD (Parasympathetic Activity): ${report.hrv.time_domain.rmssd.value.toFixed(1)} ms`);
            lines.push(`  Status: ${report.hrv.time_domain.rmssd.status} - ${this.getRMSSDDescription(report.hrv.time_domain.rmssd.status)}`);
            lines.push('');
            lines.push(`pNN50 (Beat-to-Beat Variability): ${report.hrv.time_domain.pnn50.value.toFixed(1)}%`);
            lines.push(`  Status: ${report.hrv.time_domain.pnn50.status}`);
        }

        lines.push('');
        lines.push(' STRESS & AUTONOMIC BALANCE ANALYSIS');
        lines.push('-'.repeat(60));
        lines.push(`Stress Level: ${report.stress_analysis.level.toUpperCase()}`);
        if (report.stress_analysis.stress_index !== undefined) {
            lines.push(`Stress Index: ${report.stress_analysis.stress_index.toFixed(1)}`);
        }
        lines.push('');
        lines.push(report.stress_analysis.description);
        
        if (report.stress_analysis.recommendations && report.stress_analysis.recommendations.length > 0) {
            lines.push('');
            lines.push('Recommendations:');
            report.stress_analysis.recommendations.forEach(r => lines.push(`  - ${r}`));
        }

        lines.push('');
        lines.push(' RESPIRATORY ANALYSIS');
        lines.push('-'.repeat(60));
        lines.push(`Breathing Rate: ${report.respiratory.rate.value.toFixed(1)} breaths/minute`);
        lines.push(`Status: ${report.respiratory.rate.status}`);
        lines.push(report.respiratory.recommendations[0] || '');

        lines.push('');
        lines.push(' OVERALL HEALTH INTERPRETATION');
        lines.push('-'.repeat(60));
        
        if (report.overall.positive_indicators.length > 0) {
            lines.push(' Positive Indicators:');
            report.overall.positive_indicators.forEach(pi => lines.push(`   ✓ ${pi}`));
        }
        
        lines.push('');
        
        if (report.overall.attention_areas.length > 0) {
            lines.push(' Areas for Attention:');
            report.overall.attention_areas.forEach(aa => lines.push(`   ! ${aa}`));
            lines.push('');
        }

        lines.push(' RECOMMENDATIONS:');
        report.overall.recommendations.forEach(r => lines.push(`   • ${r}`));

        lines.push('');
        lines.push('='.repeat(60));
        lines.push('DISCLAIMER: This report is for informational purposes only and');
        lines.push('should not replace professional medical advice. Consult a healthcare');
        lines.push('provider for medical concerns or before making health decisions.');
        lines.push('='.repeat(60));

        return lines.join('\n');
    }

    getSignalQualityDescription(percentage) {
        if (percentage >= 70) return ' The scan quality is excellent. Results are highly reliable.';
        if (percentage >= 50) return ' The scan quality is good. Results are reliable with minor variations possible.';
        if (percentage >= 38) return ' The scan quality is acceptable. Results may have some variation.';
        return ' The scan quality is poor. Results should be interpreted with caution.';
    }

    getSDNNDescription(status) {
        const descriptions = {
            'LOW': 'Reduced overall HRV - may indicate stress or fatigue',
            'NORMAL': 'Healthy HRV variability',
            'HIGH': 'Excellent HRV - good autonomic flexibility'
        };
        return descriptions[status] || '';
    }

    getRMSSDDescription(status) {
        const descriptions = {
            'LOW': 'Reduced parasympathetic activity - consider relaxation',
            'NORMAL': 'Good parasympathetic tone',
            'HIGH': 'Strong parasympathetic activity - excellent recovery state'
        };
        return descriptions[status] || '';
    }
}

// Export for use in main.js
if (typeof module !== 'undefined' && module.exports) {
    module.exports = HealthReportGenerator;
}

// Make available globally for browser
if (typeof self !== 'undefined') {
    self.HealthReportGenerator = HealthReportGenerator;
}
