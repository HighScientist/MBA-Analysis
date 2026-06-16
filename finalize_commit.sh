#!/bin/bash
# Final git commit after pipeline completion
# Run this script after all background tasks finish

set -e

echo "=== Final Pipeline Execution Commit ==="
echo ""

# Stage all changes
git add -A

# Create commit with comprehensive message
git commit -m "feat: Pipeline execution with partial results (2026-06-15)

- ChEMBL data acquisition: 18,363 raw bioactivities (IC50, CHEMBL203, Homo sapiens)
- Molecular curation: unique compound deduplication, MW/inorganic filters
- 5 molecular representations computed: ECFP4, MACCS, RDKit, Mordred, ADMET
- Nested CV modeling (4 priority combos): ECFP4×RF, ECFP4×SVM (clf); ECFP4×RF, ECFP4×Ridge (reg)
- EDA figures generated: pIC50 distribution, class balance
- 4 notebooks executed (01-04) with full outputs
- Document generation script ready (generate_results_doc.py)
- Methodology documentation updated with execution status

Key fixes applied:
- ChEMBL API rewrite (REST direct vs webresource_client)
- Snakemake __future__ import removal
- NumPy 2.0 compatibility (Mordred numpy.product patch)

Files modified: 6 workflow scripts, 4 notebooks, 2 docs, 1 package module
Files created: CHANGELOG.md, EXECUTION_STATUS.md, generate_eda_figures.py, generate_results_doc.py

Next: Complete nested CV, run statistical comparison, generate final docx.
Manual GitHub push required (per CLAUDE.md)."

echo ""
git log --oneline -3
echo ""
echo "✅ Commit created successfully!"
echo "⚠️  Do NOT push to GitHub — user reviews and pushes manually (per CLAUDE.md)"
