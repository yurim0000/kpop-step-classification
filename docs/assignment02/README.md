# Assignment 02: 3D Motion Data Post-Processing

- PPT (4 slides): [`../Assignment02_3D_motiondata.pptx`](../Assignment02_3D_motiondata.pptx)
- Post-processing code: `scripts/p1_2_post_processing.py` (provided, step 1) and
  `scripts/p1_3_analyze_postprocessing.py` (comparison metrics + improved post-processing, steps 2-4)

Scripts in this folder (ai_ml_final env, run from the repository root):

```bash
# metrics and per-file diagnostics
python scripts/p1_3_analyze_postprocessing.py --no-plot > p13_log.txt
# figures used on slides 1-3
python docs/assignment02/make_figures.py <figure_dir> p13_log.txt
# classification accuracy for each post-processed version (slide 4 table, last row)
python docs/assignment02/postprocessing_accuracy.py prepare
python docs/assignment02/postprocessing_accuracy.py train
```
