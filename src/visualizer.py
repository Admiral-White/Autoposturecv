import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import cv2
from typing import Dict, List, Optional
import os
from datetime import datetime
from .utils import setup_logging

logger = setup_logging()


class ResultVisualizer:
    """Visualize analysis results with plots and video overlays"""

    def __init__(self, config: Dict):
        self.config = config
        self.setup_plotting_style()

    def setup_plotting_style(self):
        """Setup consistent plotting style"""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        self.colors = plt.cm.viridis(np.linspace(0, 1, 5))

    def create_summary_plots(self, analysis_results: Dict, output_dir: str):
        """Create comprehensive summary plots"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Transform analysis results to expected format
        transformed = self._transform_analysis_results(analysis_results)

        # 1. Percentile Plot
        self._plot_percentiles(transformed.get('percentiles', {}), output_dir)

        # 2. Time Proportion Plot
        self._plot_time_proportions(transformed.get('time_proportions', {}), output_dir)

        # 3. Movement Speed Plot
        self._plot_movement_speeds(transformed.get('movement_characteristics', {}), output_dir)

        # 4. Risk Assessment Plot
        self._plot_risk_assessment(transformed.get('risk_assessment', {}), output_dir)

        # 5. Combined Summary Figure
        self._create_combined_summary(analysis_results, output_dir)
    
    def _transform_analysis_results(self, results: Dict) -> Dict:
        """Transform analysis results to visualizer-expected format"""
        transformed = {}
        
        # Extract percentiles from risk_summary
        risk_summary = results.get('risk_summary', {})
        percentiles = {}
        for joint in ['neck', 'trunk', 'upper_arms']:
            if joint in risk_summary:
                data = risk_summary[joint]
                percentiles[f'{joint}_angle'] = {
                    'p50': data.get('mean_angle', 0),
                    'p90': data.get('p95_angle', 0),
                    'p95': data.get('p95_angle', 0)
                }
                if 'mean_velocity' in data:
                    percentiles[f'{joint}_angle_velocity'] = {
                        'p50': data.get('mean_velocity', 0),
                        'p90': data.get('p95_velocity', 0),
                        'p95': data.get('max_velocity', 0)
                    }
        transformed['percentiles'] = percentiles
        
        # Transform exposure_analysis to time_proportions
        exposure = results.get('exposure_analysis', {})
        time_proportions = {}
        for joint in ['neck', 'trunk', 'upper_arms']:
            if joint in exposure:
                joint_key = f'{joint}_angle'
                time_proportions[joint_key] = {}
                for threshold in ['>20deg', '>30deg', '>45deg', '>60deg']:
                    if threshold in exposure[joint]:
                        # Calculate percentage from exposure index (approximate)
                        exp_idx = exposure[joint][threshold]['exposure_index']
                        percentage = min(exp_idx * 10, 100)  # Rough conversion
                        time_proportions[joint_key][threshold] = {
                            'percentage': percentage,
                            'proportion': percentage / 100
                        }
        transformed['time_proportions'] = time_proportions
        
        # Extract movement characteristics from risk_summary
        movement_chars = {}
        for joint in ['neck', 'trunk', 'upper_arms']:
            if joint in risk_summary and 'mean_velocity' in risk_summary[joint]:
                data = risk_summary[joint]
                movement_chars[joint] = {
                    'mean_speed': data.get('mean_velocity', 0),
                    'max_speed': data.get('max_velocity', 0),
                    'p50_speed': data.get('mean_velocity', 0),
                    'p90_speed': data.get('p95_velocity', 0),
                    'time_static': 0.2,  # Placeholder
                    'time_moving': 0.8   # Placeholder
                }
        transformed['movement_characteristics'] = movement_chars
        
        # Map RULA/REBA/RAMP to risk_assessment
        rula = results.get('rula_analysis', {})
        reba = results.get('reba_analysis', {})
        ramp = results.get('ramp_analysis', {})
        
        transformed['risk_assessment'] = {
            'rula': rula,
            'reba': {
                'mean_score': reba.get('mean_score', 0),
                'max_score': reba.get('max_score', 0),
                'p95_score': reba.get('p95_score', 0),
                'risk_levels': reba.get('risk_level_distribution', {})
            },
            'ramp': ramp,
            'posture_classification': results.get('posture_classification', {})
        }
        
        return transformed

    def _plot_percentiles(self, percentiles: Dict, output_dir: str):
        """Plot 50th and 90th percentiles for angles and velocities"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Percentile Analysis of Joint Angles and Velocities', fontsize=16, fontweight='bold')

        # Angle percentiles
        angle_data = {}
        for angle_name, p_data in percentiles.items():
            if 'angle' in angle_name and 'velocity' not in angle_name:
                angle_data[angle_name] = p_data

        if angle_data:
            ax1 = axes[0, 0]
            angle_names = list(angle_data.keys())
            p50_values = [angle_data[name].get('p50', 0) for name in angle_names]
            p90_values = [angle_data[name].get('p90', 0) for name in angle_names]

            x = np.arange(len(angle_names))
            width = 0.35

            bars1 = ax1.bar(x - width / 2, p50_values, width, label='P50 (Typical)', color=self.colors[0], alpha=0.8)
            bars2 = ax1.bar(x + width / 2, p90_values, width, label='P90 (Peak)', color=self.colors[2], alpha=0.8)

            # Add threshold reference lines
            ax1.axhline(y=20, color='green', linestyle='--', alpha=0.5, label='Safe (<20°)')
            ax1.axhline(y=45, color='orange', linestyle='--', alpha=0.5, label='Warning (45°)')
            ax1.axhline(y=60, color='red', linestyle='--', alpha=0.5, label='Danger (60°)')

            ax1.set_xlabel('Joint Angles', fontweight='bold')
            ax1.set_ylabel('Angle (degrees)', fontweight='bold')
            ax1.set_title('Angle Percentiles with Risk Thresholds', fontweight='bold')
            ax1.set_xticks(x)
            ax1.set_xticklabels([name.replace('_', ' ').title() for name in angle_names], rotation=45, ha='right')
            ax1.legend(loc='upper left', fontsize=9)
            ax1.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    if height > 0:
                        ax1.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.1f}', ha='center', va='bottom', fontsize=8)
        else:
            ax1 = axes[0, 0]
            ax1.text(0.5, 0.5, 'NO ANGLE DATA AVAILABLE\n\nPossible reasons:\n• No poses detected in video\n• Insufficient landmark visibility\n• Video processing incomplete',
                    ha='center', va='center', transform=ax1.transAxes, fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            ax1.set_title('Angle Percentiles', fontweight='bold')
            ax1.axis('off')

        # Velocity percentiles
        velocity_data = {}
        for vel_name, p_data in percentiles.items():
            if 'velocity' in vel_name:
                velocity_data[vel_name] = p_data

        if velocity_data:
            ax2 = axes[0, 1]
            vel_names = list(velocity_data.keys())
            p50_vel = [velocity_data[name].get('p50', 0) for name in vel_names]
            p90_vel = [velocity_data[name].get('p90', 0) for name in vel_names]

            x = np.arange(len(vel_names))
            width = 0.35

            bars1 = ax2.bar(x - width / 2, p50_vel, width, label='P50 (Typical)', color=self.colors[1], alpha=0.8)
            bars2 = ax2.bar(x + width / 2, p90_vel, width, label='P90 (Peak)', color=self.colors[3], alpha=0.8)

            # Add velocity threshold lines
            ax2.axhline(y=15, color='green', linestyle='--', alpha=0.5, label='Slow (<15°/s)')
            ax2.axhline(y=30, color='orange', linestyle='--', alpha=0.5, label='Fast (30°/s)')

            ax2.set_xlabel('Joint Velocities', fontweight='bold')
            ax2.set_ylabel('Velocity (degrees/second)', fontweight='bold')
            ax2.set_title('Velocity Percentiles with Speed Thresholds', fontweight='bold')
            ax2.set_xticks(x)
            ax2.set_xticklabels([name.replace('_', ' ').replace('velocity', '').title() for name in vel_names], rotation=45, ha='right')
            ax2.legend(loc='upper left', fontsize=9)
            ax2.grid(True, alpha=0.3)
            
            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    if height > 0:
                        ax2.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.1f}', ha='center', va='bottom', fontsize=8)
        else:
            ax2 = axes[0, 1]
            ax2.text(0.5, 0.5, 'NO VELOCITY DATA AVAILABLE\n\nVelocity requires:\n• Multiple frames with valid poses\n• Temporal tracking enabled\n• Sufficient frame rate',
                    ha='center', va='center', transform=ax2.transAxes, fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            ax2.set_title('Velocity Percentiles', fontweight='bold')
            ax2.axis('off')

        # Angle distribution over time (placeholder - would need time series data)
        axes[1, 0].text(0.5, 0.5, 'TIME SERIES ANALYSIS\n\nShows angle changes over time\n\nRequires:\n• Full angle dataset\n• Timestamp information\n• Continuous tracking',
                        ha='center', va='center', transform=axes[1, 0].transAxes, fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        axes[1, 0].set_title('Angle Time Series (Not Implemented)', fontweight='bold')
        axes[1, 0].axis('off')

        # Risk score distribution
        axes[1, 1].text(0.5, 0.5, 'RISK SCORE DISTRIBUTION\n\nShows RULA/REBA score frequency\n\nSee Risk Assessment plot\nfor detailed scores',
                        ha='center', va='center', transform=axes[1, 1].transAxes, fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        axes[1, 1].set_title('Risk Assessment (See Separate Plot)', fontweight='bold')
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'percentile_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_time_proportions(self, time_props: Dict, output_dir: str):
        """Plot proportion of time spent beyond threshold angles"""
        if not time_props:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Time Proportion Analysis: Percentage of Time Beyond Threshold Angles', fontsize=16)

        # Prepare data for each joint
        joints = ['neck_angle', 'trunk_angle', 'upper_arms_angle', 'trunk_flexion']

        for idx, joint in enumerate(joints):
            if joint in time_props:
                ax = axes[idx // 2, idx % 2]

                thresholds = sorted(time_props[joint].keys())
                percentages = [time_props[joint][t]['percentage'] for t in thresholds]
                threshold_values = [float(t.replace('>', '').replace('deg', '')) for t in thresholds]

                bars = ax.bar(range(len(thresholds)), percentages, color=self.colors[:len(thresholds)])

                # Add value labels on bars
                for bar, percentage in zip(bars, percentages):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                            f'{percentage:.1f}%', ha='center', va='bottom', fontsize=9)

                ax.set_xlabel('Threshold (degrees)')
                ax.set_ylabel('Percentage of Time')
                ax.set_title(f'{joint.replace("_", " ").title()}')
                ax.set_xticks(range(len(thresholds)))
                ax.set_xticklabels([f'>{v}°' for v in threshold_values])
                ax.set_ylim([0, max(percentages) * 1.2 if max(percentages) > 0 else 100])
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'time_proportions.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_movement_speeds(self, movement_stats: Dict, output_dir: str):
        """Plot movement speed characteristics"""
        if not movement_stats:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Movement Speed Analysis', fontsize=16)

        joints = list(movement_stats.keys())

        # Plot 1: Mean and Max Speeds
        ax1 = axes[0, 0]
        mean_speeds = [movement_stats[j].get('mean_speed', 0) for j in joints]
        max_speeds = [movement_stats[j].get('max_speed', 0) for j in joints]

        x = np.arange(len(joints))
        width = 0.35

        ax1.bar(x - width / 2, mean_speeds, width, label='Mean Speed', color=self.colors[0])
        ax1.bar(x + width / 2, max_speeds, width, label='Max Speed', color=self.colors[1])

        ax1.set_xlabel('Joints')
        ax1.set_ylabel('Speed (degrees/second)')
        ax1.set_title('Movement Speed Statistics')
        ax1.set_xticks(x)
        ax1.set_xticklabels([j.title() for j in joints])
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Percentile Speeds
        ax2 = axes[0, 1]
        p50_speeds = [movement_stats[j].get('p50_speed', 0) for j in joints]
        p90_speeds = [movement_stats[j].get('p90_speed', 0) for j in joints]

        ax2.bar(x - width / 2, p50_speeds, width, label='50th Percentile', color=self.colors[2])
        ax2.bar(x + width / 2, p90_speeds, width, label='90th Percentile', color=self.colors[3])

        ax2.set_xlabel('Joints')
        ax2.set_ylabel('Speed (degrees/second)')
        ax2.set_title('Speed Percentiles')
        ax2.set_xticks(x)
        ax2.set_xticklabels([j.title() for j in joints])
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Time Static vs Moving
        ax3 = axes[1, 0]
        time_static = [movement_stats[j].get('time_static', 0) * 100 for j in joints]
        time_moving = [movement_stats[j].get('time_moving', 0) * 100 for j in joints]

        ax3.bar(x - width / 2, time_static, width, label='Static (<5°/s)', color=self.colors[0])
        ax3.bar(x + width / 2, time_moving, width, label='Moving (≥5°/s)', color=self.colors[2])

        ax3.set_xlabel('Joints')
        ax3.set_ylabel('Percentage of Time (%)')
        ax3.set_title('Time Allocation: Static vs Moving')
        ax3.set_xticks(x)
        ax3.set_xticklabels([j.title() for j in joints])
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Plot 4: Speed Distribution (placeholder)
        axes[1, 1].text(0.5, 0.5, 'Speed Distribution Analysis\n(Requires full velocity dataset)',
                        ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Velocity Distribution')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'movement_speeds.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_risk_assessment(self, risk_data: Dict, output_dir: str):
        """Plot risk assessment results"""
        if not risk_data:
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # RULA Scores
        if 'rula' in risk_data:
            rula = risk_data['rula']
            ax1 = axes[0]

            scores = ['Mean', 'Max', 'P95']
            values = [rula.get('mean_score', 0), rula.get('max_score', 0), rula.get('p95_score', 0)]

            bars = ax1.bar(scores, values, color=['blue', 'orange', 'green'])
            ax1.set_ylabel('RULA Score (1-7)')
            ax1.set_title('RULA Score Analysis')
            ax1.set_ylim([0, 7.5])
            ax1.grid(True, alpha=0.3)

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                         f'{value:.2f}', ha='center', va='bottom')

        # REBA Scores and Risk Levels
        if 'reba' in risk_data:
            reba = risk_data['reba']

            # REBA Scores
            ax2 = axes[1]
            scores = ['Mean', 'Max', 'P95']
            values = [reba.get('mean_score', 0), reba.get('max_score', 0), reba.get('p95_score', 0)]

            bars = ax2.bar(scores, values, color=['blue', 'orange', 'green'])
            ax2.set_ylabel('REBA Score (1-12)')
            ax2.set_title('REBA Score Analysis')
            ax2.set_ylim([0, 12.5])
            ax2.grid(True, alpha=0.3)

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                         f'{value:.2f}', ha='center', va='bottom')

            # REBA Risk Levels
            ax3 = axes[2]
            if 'risk_levels' in reba:
                risk_levels_data = reba['risk_levels']
                risk_levels = ['Low', 'Medium', 'High', 'Very High']
                risk_values = []
                
                for level_key in ['low', 'medium', 'high', 'very_high']:
                    level_data = risk_levels_data.get(level_key, 0)
                    if isinstance(level_data, dict):
                        risk_values.append(level_data.get('percentage', 0))
                    else:
                        risk_values.append(level_data * 100 if level_data < 1 else level_data)

                bars = ax3.bar(risk_levels, risk_values,
                               color=['green', 'yellow', 'orange', 'red'])
                ax3.set_ylabel('Percentage of Time (%)')
                ax3.set_title('REBA Risk Level Distribution')
                ax3.set_ylim([0, 100])
                ax3.grid(True, alpha=0.3)

                # Add value labels
                for bar, value in zip(bars, risk_values):
                    height = bar.get_height()
                    ax3.text(bar.get_x() + bar.get_width() / 2., height + 1,
                             f'{value:.1f}%', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'risk_assessment.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _create_combined_summary(self, analysis_results: Dict, output_dir: str):
        """Create a comprehensive summary figure"""
        fig = plt.figure(figsize=(16, 12))
        fig.suptitle('AutoPostureCV - Complete Posture Analysis Summary\n' +
                     datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                     fontsize=18, fontweight='bold')

        # Create a grid for subplots
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

        # 1. Key Statistics (Top left)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.text(0.5, 0.5, 'Posture Analysis\nSummary Statistics',
                 ha='center', va='center', transform=ax1.transAxes, fontsize=14)
        ax1.set_title('Key Metrics', fontsize=12, fontweight='bold')
        ax1.axis('off')

        # 2. Percentile Summary (Top middle)
        ax2 = fig.add_subplot(gs[0, 1:3])
        if 'percentiles' in analysis_results:
            # Simplified percentile display
            percentiles = analysis_results['percentiles']
            angle_data = []
            for angle_name, p_data in percentiles.items():
                if 'velocity' not in angle_name:
                    angle_data.append(f"{angle_name.replace('_', ' ').title()}: "
                                      f"P50={p_data.get('p50', 0):.1f}°, "
                                      f"P90={p_data.get('p90', 0):.1f}°")

            text_content = "Angle Percentiles:\n" + "\n".join(angle_data[:4])
            ax2.text(0.05, 0.95, text_content, ha='left', va='top',
                     transform=ax2.transAxes, fontsize=10,
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax2.set_title('Percentile Summary', fontsize=12, fontweight='bold')
        ax2.axis('off')

        # 3. Time Proportions (Top right)
        ax3 = fig.add_subplot(gs[0, 3])
        if 'time_proportions' in analysis_results:
            time_props = analysis_results['time_proportions']
            if 'trunk_angle' in time_props:
                trunk_data = time_props['trunk_angle']
                text_content = "Trunk Angle Time:\n"
                for threshold, data in trunk_data.items():
                    text_content += f"{threshold}: {data['percentage']:.1f}%\n"
                ax3.text(0.05, 0.95, text_content, ha='left', va='top',
                         transform=ax3.transAxes, fontsize=9,
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        ax3.set_title('Time Proportions', fontsize=12, fontweight='bold')
        ax3.axis('off')

        # 4. Movement Analysis (Middle left)
        ax4 = fig.add_subplot(gs[1, 0])
        if 'movement_characteristics' in analysis_results:
            move_data = analysis_results['movement_characteristics']
            text_content = "Movement Speeds:\n"
            for joint, stats in move_data.items():
                text_content += f"{joint.title()}:\n"
                text_content += f"  Mean: {stats.get('mean_speed', 0):.1f}°/s\n"
                text_content += f"  P90: {stats.get('p90_speed', 0):.1f}°/s\n"
            ax4.text(0.05, 0.95, text_content, ha='left', va='top',
                     transform=ax4.transAxes, fontsize=8,
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        ax4.set_title('Movement Analysis', fontsize=12, fontweight='bold')
        ax4.axis('off')

        # 5. Risk Assessment (Middle right)
        ax5 = fig.add_subplot(gs[1, 1:])
        rula = analysis_results.get('rula_analysis', {})
        reba = analysis_results.get('reba_analysis', {})
        
        text_content = "Ergonomic Risk:\n"
        
        if rula:
            text_content += f"RULA Mean: {rula.get('mean_score', 0):.2f}\n"
            text_content += f"High Risk Time: {rula.get('time_changes_needed', 0) * 100:.1f}%\n"
        
        if reba:
            text_content += f"\nREBA Mean: {reba.get('mean_score', 0):.2f}\n"
            risk_dist = reba.get('risk_level_distribution', {})
            if risk_dist:
                high_pct = risk_dist.get('high', {}).get('percentage', 0) if isinstance(risk_dist.get('high'), dict) else 0
                very_high_pct = risk_dist.get('very_high', {}).get('percentage', 0) if isinstance(risk_dist.get('very_high'), dict) else 0
                text_content += f"High/V.High: {high_pct + very_high_pct:.1f}%"
        
        ax5.text(0.05, 0.95, text_content, ha='left', va='top',
                 transform=ax5.transAxes, fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
        ax5.set_title('Risk Assessment', fontsize=12, fontweight='bold')
        ax5.axis('off')

        # 6. Posture Classification (Bottom left)
        ax6 = fig.add_subplot(gs[2:, :2])
        posture_data = analysis_results.get('posture_classification', {})
        if posture_data:
            labels = []
            sizes = []
            for key, value in posture_data.items():
                if isinstance(value, dict) and 'percentage' in value:
                    labels.append(key.title())
                    sizes.append(value['percentage'])
            
            if sizes and sum(sizes) > 0:
                colors = ['green', 'yellow', 'orange', 'red']
                wedges, texts, autotexts = ax6.pie(sizes, labels=labels, colors=colors[:len(sizes)],
                                                   autopct='%1.1f%%', startangle=90)
                ax6.set_title('Posture Classification', fontsize=12, fontweight='bold')
                
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
            else:
                ax6.text(0.5, 0.5, 'No posture data', ha='center', va='center', transform=ax6.transAxes)
                ax6.axis('off')
        else:
            ax6.text(0.5, 0.5, 'No posture data', ha='center', va='center', transform=ax6.transAxes)
            ax6.axis('off')

        # 7. Recommendations (Bottom right)
        ax7 = fig.add_subplot(gs[2:, 2:])
        recommendations = self._generate_recommendations(analysis_results)
        ax7.text(0.05, 0.95, "Key Recommendations:\n\n" + recommendations,
                 ha='left', va='top', transform=ax7.transAxes, fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='lightgoldenrodyellow', alpha=0.8))
        ax7.set_title('Recommendations', fontsize=12, fontweight='bold')
        ax7.axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'complete_summary.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    def _generate_recommendations(self, analysis_results: Dict) -> str:
        """Generate ergonomic recommendations based on analysis"""
        recommendations = []

        # Check time proportions
        if 'time_proportions' in analysis_results:
            time_props = analysis_results['time_proportions']

            # Trunk flexion recommendations
            if 'trunk_flexion' in time_props:
                trunk_data = time_props['trunk_flexion']
                if '>20deg' in trunk_data and trunk_data['>20deg']['percentage'] > 30:
                    recommendations.append("• Reduce time in forward-bent postures")
                if '>45deg' in trunk_data and trunk_data['>45deg']['percentage'] > 10:
                    recommendations.append("• Implement ergonomic aids for deep bending tasks")

            # Neck angle recommendations
            if 'neck_angle' in time_props:
                neck_data = time_props['neck_angle']
                if '>20deg' in neck_data and neck_data['>20deg']['percentage'] > 40:
                    recommendations.append("• Adjust work height to reduce neck strain")

        # Check movement speeds
        if 'movement_characteristics' in analysis_results:
            move_data = analysis_results['movement_characteristics']
            for joint, stats in move_data.items():
                if stats.get('p90_speed', 0) > 30:
                    recommendations.append(f"• Reduce rapid {joint} movements")

        # Check risk scores
        if 'risk_assessment' in analysis_results:
            risk_data = analysis_results['risk_assessment']

            if 'rula' in risk_data:
                rula = risk_data['rula']
                if rula.get('mean_score', 0) > 4:
                    recommendations.append("• Redesign tasks to reduce RULA scores")
                if rula.get('time_high_risk', 0) > 0.2:
                    recommendations.append("• Schedule breaks during high-risk tasks")

        if not recommendations:
            recommendations = ["• Posture analysis indicates acceptable working postures",
                               "• Continue current practices with regular monitoring"]

        return "\n".join(recommendations)

    def create_annotated_video(self, video_path: str, angles_df: pd.DataFrame,
                               output_path: str, fps: int = 30):
        """Create annotated video with pose overlay and angle information"""
        import mediapipe as mp
        
        # Initialize MediaPipe for drawing
        try:
            mp_pose = mp.solutions.pose
            mp_drawing = mp.solutions.drawing_utils
            mp_drawing_styles = mp.solutions.drawing_styles
        except AttributeError:
            from mediapipe.python.solutions import pose as mp_pose
            from mediapipe.python.solutions import drawing_utils as mp_drawing
            from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
        
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        cap = cv2.VideoCapture(video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame for pose detection
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            
            # Draw pose landmarks on frame
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                )

            # Get angle data for this frame
            if frame_idx < len(angles_df):
                row = angles_df.iloc[frame_idx]

                # Create semi-transparent overlay for text
                overlay = frame.copy()
                cv2.rectangle(overlay, (10, 10), (350, 150), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                # Display key angles with color coding
                y_offset = 35
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                thickness = 2

                # Helper function to get color based on angle
                def get_color(angle, thresholds):
                    if angle < thresholds[0]:
                        return (0, 255, 0)  # Green - Safe
                    elif angle < thresholds[1]:
                        return (0, 255, 255)  # Yellow - Caution
                    elif angle < thresholds[2]:
                        return (0, 165, 255)  # Orange - Warning
                    else:
                        return (0, 0, 255)  # Red - Danger

                # Trunk angle
                if 'trunk_flexion' in angles_df.columns:
                    trunk_angle = row['trunk_flexion']
                    color = get_color(trunk_angle, [20, 45, 60])
                    text = f"Trunk: {trunk_angle:.1f}\u00b0"
                    cv2.putText(frame, text, (20, y_offset), font, font_scale, color, thickness)
                    y_offset += 35

                # Neck angle
                if 'neck_angle' in angles_df.columns:
                    neck_angle = row['neck_angle']
                    color = get_color(neck_angle, [15, 30, 45])
                    text = f"Neck: {neck_angle:.1f}\u00b0"
                    cv2.putText(frame, text, (20, y_offset), font, font_scale, color, thickness)
                    y_offset += 35

                # Arms angle
                if 'upper_arms_angle' in angles_df.columns:
                    arm_angle = row['upper_arms_angle']
                    color = get_color(arm_angle, [20, 45, 90])
                    text = f"Arms: {arm_angle:.1f}\u00b0"
                    cv2.putText(frame, text, (20, y_offset), font, font_scale, color, thickness)
                    y_offset += 35

                # Add legend
                legend_y = height - 80
                cv2.rectangle(frame, (10, legend_y - 10), (200, height - 10), (0, 0, 0), -1)
                cv2.putText(frame, "Risk Level:", (20, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, "Safe", (20, legend_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.putText(frame, "Caution", (80, legend_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.putText(frame, "Danger", (150, legend_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        pose.close()
        logger.info(f"Annotated video with pose landmarks saved to {output_path}")