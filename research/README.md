# Research Data Exports

This folder contains CSV files exported for statistical analysis and research purposes.

## Files in This Folder

When you run analysis with HIPE or Wergonomics frameworks, the following CSV files are automatically generated:

### HIPE Framework Exports
- `hipe_arm_elevation.csv` - Arm elevation exposure metrics
- `hipe_trunk_flexion.csv` - Trunk flexion exposure metrics
- `hipe_velocity_categories.csv` - Movement velocity distributions
- `hipe_recovery.csv` - Neutral posture recovery metrics

### Wergonomics Framework Exports
- `wergonomics_arm_elevation.csv` - Arm elevation exposure metrics
- `wergonomics_trunk_flexion.csv` - Trunk flexion exposure metrics
- `wergonomics_velocity_categories.csv` - Movement velocity distributions
- `wergonomics_recovery.csv` - Neutral posture recovery metrics

## Purpose

These files are designed for:
- Statistical analysis in R, Python, SPSS, or other software
- Comparison across multiple workers or tasks
- Longitudinal studies tracking changes over time
- Academic research and publication
- Compliance reporting and documentation

## File Format

All files are in CSV (Comma-Separated Values) format and can be opened with:
- Microsoft Excel
- Google Sheets
- R (read.csv)
- Python pandas (pd.read_csv)
- SPSS
- Any text editor

## Detailed Interpretation

For a complete guide on how to interpret these files, see:
**`CSV_INTERPRETATION_GUIDE.md`** in the project root directory

## Quick Reference

### Arm Elevation Files
- Shows percentage of time arms were above 30°, 60°, and 90°
- Action levels: >30° for <50% time, >60° for <10% time

### Trunk Flexion Files
- Shows percentage of time trunk was bent beyond 30°, 45°, 60°, 90°
- Action level: >45° for <12.5% time (1 hour per 8-hour day)

### Velocity Categories Files
- Categorizes movements as low (<2.5°/s), medium (2.5-45°/s), or high (>45°/s)
- High percentages of fast movements may indicate rushed or awkward work

### Recovery Files
- Tracks how often joints return to neutral postures
- Includes frequency, duration, and total recovery time
- Low recovery frequency indicates prolonged awkward postures

## Using These Files

### For Statistical Analysis
```python
import pandas as pd

# Load arm elevation data
arm_data = pd.read_csv('hipe_arm_elevation.csv')

# Calculate mean exposure across all joints
mean_30 = arm_data['time_30'].mean()
mean_60 = arm_data['time_60'].mean()

print(f"Average time >30°: {mean_30:.1f}%")
print(f"Average time >60°: {mean_60:.1f}%")
```

### For Comparison Studies
```r
# Load multiple files for comparison
worker1 <- read.csv("worker1/research/hipe_arm_elevation.csv")
worker2 <- read.csv("worker2/research/hipe_arm_elevation.csv")

# Compare exposures
t.test(worker1$time_60, worker2$time_60)
```

### For Excel Analysis
1. Open the CSV file in Excel
2. Use pivot tables to summarize data
3. Create charts to visualize exposure patterns
4. Calculate statistics (mean, median, max)

## Data Quality

- All percentages should sum to 100% (with small rounding errors)
- Missing data is indicated by empty cells or NaN
- Negative values should not appear (except in velocity data)
- Check the main analysis JSON file for metadata (fps, duration, etc.)

## Citation

If you use this data in publications, please cite:

```bibtex
@software{autoposturecv2026,
  title={AutoPostureCV: Automated Posture Analysis with Computer Vision},
  author={Okon, Mkpouto and Inyang, Michael},
  year={2026},
  version={1.0.0}
}
```

## References

- Arvidsson et al. (2021) - Action levels for arm elevation
- Lind et al. (2020) - RAMP development and trunk flexion limits
- Forsman et al. (2022) - Velocity conversion and categorization

## Support

For questions about these files:
1. See `CSV_INTERPRETATION_GUIDE.md` for detailed explanations
2. Check the main README.md for system documentation
3. Review the PDF reports for visual summaries
4. Contact the development team for technical support

---

**Note**: If this folder is empty, it means no frameworks with export capabilities were enabled during analysis. Run analysis with `--hipe` or `--wergonomics` flags to generate these files.
