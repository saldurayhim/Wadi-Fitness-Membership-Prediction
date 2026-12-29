# Wadi Fitness Clubs — retention decisions
## 1. Framing
Predict non-renewal before the expiry month; one membership expiry per row. All 12,000 supplied rows assumed eligible; no row exclusions. Call SAR 25; lapse SAR 600; success 25%; monthly capacity 20%. Exclude IDs, age, dates as inputs and the two outcome-derived fields.
## 2. Baseline
                       AP  saving_per_row
model                                    
Low visits rule  0.406599        8.632348
No action        0.229723        0.000000
## 3. Pipeline and validation
Median imputation, one-hot encoding, scaling for linear model, fitted in each training fold. Four expanding monthly folds with a one-month gap. Test: [Period('2026-03', 'M'), Period('2026-04', 'M'), Period('2026-05', 'M'), Period('2026-06', 'M')]; opened 2026-12-29T23:30:18.131042+00:00.
## 4. Leakage audit
Exit survey is suspected post-outcome; member lapse rate is suspected outcome-derived. Development-only cross-tab and aggregate checks in notebook.
              stage  mean_AUC  std_AUC    change
Both suspect fields  0.999943 0.000073       NaN
 Remove exit survey  0.912290 0.005852 -0.087653
        Remove both  0.778939 0.011494 -0.133352
## 5. Models
                           AP                 AUC           saving_per_row          
                         mean       std      mean       std           mean       std
model                                                                               
Gradient boosting    0.485328  0.037764  0.759638  0.015614       9.584258  1.295324
Logistic regression  0.522178  0.022747  0.778939  0.011494      10.469259  1.422166
Low visits rule      0.406599  0.041500  0.721512  0.013234       8.632348  1.389932
No action            0.229723  0.025060  0.500000  0.000000       0.000000  0.000000
## 6. Metrics and threshold
![PR](results/precision_recall.png)
![Calibration](results/calibration.png)
Frozen threshold 0.3182, break-even 0.1667. Final result: {"AP": 0.5487600666595062, "AUC": 0.755881673731181, "coverage": 0.19936833793920253, "recall": 0.38543046357615895, "precision": 0.5762376237623762, "FPR": 0.1203599550056243, "FP": 214, "FN": 464, "saving_per_row": 12.248322147651006, "expected_cost": 421975.0, "Brier": 0.18041648479603462, "threshold": 0.3182051282051282, "model": "linear", "n": 2533, "total_expected_saving": 31025.0}.
## 7. Errors by slice
Weakest linear slice: monthly. Approximate recall interval: 0.141 to 0.233.
              n    recall       FPR        AP  saving_per_row  recall_new   FPR_new    AP_new  saving_per_row_new  recall_change
plan                                                                                                                            
annual     1364  0.377163  0.137674  0.431600        7.276393    0.401384  0.128372  0.430859            8.101173       0.024221
monthly    1378  0.215328  0.039855  0.441895        4.553701    0.208029  0.048007  0.428934            4.208999      -0.007299
quarterly  1363  0.337079  0.093066  0.439416        6.382979    0.325843  0.090328  0.437607            6.162876      -0.011236
student    1308  0.645084  0.291807  0.572700       20.737768    0.664269  0.285073  0.585209           21.616972       0.019185
## 8. Comparison
Minimum worthwhile effect: 2.0 SAR/row. Member-cluster paired intervals:
   model    effect      lo95      hi95  adjusted_lower  adjusted_upper
    tree -0.886754 -1.512938 -0.305073       -1.602087       -0.218214
improved -0.609643 -1.211802 -0.027669       -1.296032        0.074420
Decision: linear.
## 9. Who is harmed, and limits
Misses lose retention opportunities; false alarms waste staff time and may annoy members. Synthetic data, assumed feature timing, modeled rather than causal savings; repeated members and temporal dependence limit generalisation. No IDs or age used as model features.
## 10. Reproduce
`python -m pip install -r requirements-lock.txt` then `jupyter nbconvert --to notebook --execute Wadi_Capstone_Demo.ipynb --output Wadi_Capstone_Executed.ipynb` from the repository directory. Seed 42. See results/run_log.json for environment and data hash.
