## Training

### 2022-11-26
```
(venv3.9_20221126) stweil@ocr-01:~/src/gitlab/scripta/escriptorium/Juristische_Konsilien_Tuebingen/Transkribus_Exporte$ time nice ketos train -f page -t list.train -e list.eval -o Juristische_Konsilien_Tuebingen+256 -d cuda:0 --augment --workers 24 -r 0.0001 -B 1 --min-epochs 200 --lag 20 -w 0 -s '[256,64,0,1 Cr4,2,8,4,2 Cr4,2,32,1,1 Mp4,2,4,2 Cr3,3,64,1,1 Mp1,2,1,2 S1(1x0)1,3 Lbx256 Do0.5 Lbx256 Do0.5 Lbx256 Do0.5 Cr255,1,85,1,1]'
Torch version 1.14.0.dev20221125+cu117 has not been tested with coremltools. You may run into unexpected errors. Torch 1.12.1 is the most recent version that has been tested.
[11/26/22 09:28:53] WARNING  alphabet mismatch: chars in training set only: {'’', '=', '‡', 'º', 'ꝸ', 'X', '╒', '†', '♃', '[', 'Ü', '½', ']', 'û', 'ꝯ', 'ꝟ'} (not included in accuracy test during        train.py:307
                             training)                                                                                                                                                                                
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
IPU available: False, using: 0 IPUs
HPU available: False, using: 0 HPUs
`Trainer(val_check_interval=1.0)` was configured so validation will run at the end of the training epoch..
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
┏━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃    ┃ Name      ┃ Type                     ┃ Params ┃
┡━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ 0  │ net       │ MultiParamSequential     │ 15.2 M │
│ 1  │ net.C_0   │ ActConv2D                │     72 │
│ 2  │ net.C_1   │ ActConv2D                │  2.1 K │
│ 3  │ net.Mp_2  │ MaxPool                  │      0 │
│ 4  │ net.C_3   │ ActConv2D                │ 18.5 K │
│ 5  │ net.Mp_4  │ MaxPool                  │      0 │
│ 6  │ net.S_5   │ Reshape                  │      0 │
│ 7  │ net.L_6   │ TransposedSummarizingRNN │  921 K │
│ 8  │ net.Do_7  │ Dropout                  │      0 │
│ 9  │ net.L_8   │ TransposedSummarizingRNN │  1.6 M │
│ 10 │ net.Do_9  │ Dropout                  │      0 │
│ 11 │ net.L_10  │ TransposedSummarizingRNN │  1.6 M │
│ 12 │ net.Do_11 │ Dropout                  │      0 │
│ 13 │ net.C_12  │ ActConv2D                │ 11.1 M │
│ 14 │ net.O_13  │ LinSoftmax               │ 10.4 K │
└────┴───────────┴──────────────────────────┴────────┘
Trainable params: 15.2 M                                                                                                                                                                                              
Non-trainable params: 0                                                                                                                                                                                               
Total params: 15.2 M                                                                                                                                                                                                  
Total estimated model params size (MB): 60                                                                                                                                                                            
stage 0/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:21 val_accuracy: 0.00452  early_stopping: 0/20 0.00452
stage 1/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.04285  early_stopping: 0/20 0.04285
stage 2/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.03587  early_stopping: 1/20 0.04285
stage 3/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.03603  early_stopping: 2/20 0.04285
stage 4/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.21317  early_stopping: 0/20 0.21317
stage 5/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:19 val_accuracy: 0.27053  early_stopping: 0/20 0.27053
stage 6/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.33514  early_stopping: 0/20 0.33514
stage 7/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.36232  early_stopping: 0/20 0.36232
stage 8/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.41037  early_stopping: 0/20 0.41037
stage 9/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.43547  early_stopping: 0/20 0.43547
stage 10/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.48354  early_stopping: 0/20 0.48354
stage 11/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.53467  early_stopping: 0/20 0.53467
stage 12/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.57232  early_stopping: 0/20 0.57232
stage 13/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.60660  early_stopping: 0/20 0.60660
stage 14/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.63319  early_stopping: 0/20 0.63319
stage 15/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:20 val_accuracy: 0.66243  early_stopping: 0/20 0.66243
stage 16/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.67968  early_stopping: 0/20 0.67968
stage 17/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:19 val_accuracy: 0.69946  early_stopping: 0/20 0.69946
stage 18/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.71565  early_stopping: 0/20 0.71565
stage 19/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.73442  early_stopping: 0/20 0.73442
stage 20/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.74554  early_stopping: 0/20 0.74554
stage 21/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.75933  early_stopping: 0/20 0.75933
stage 22/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.77222  early_stopping: 0/20 0.77222
stage 23/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.76541  early_stopping: 1/20 0.77222
stage 24/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.77811  early_stopping: 0/20 0.77811
stage 25/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.78512  early_stopping: 0/20 0.78512
stage 26/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:20 val_accuracy: 0.79349  early_stopping: 0/20 0.79349
stage 27/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:14 val_accuracy: 0.79869  early_stopping: 0/20 0.79869
stage 28/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.79875  early_stopping: 0/20 0.79875
stage 29/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.80726  early_stopping: 0/20 0.80726
stage 30/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.80875  early_stopping: 0/20 0.80875
stage 31/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.81809  early_stopping: 0/20 0.81809
stage 32/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.82413  early_stopping: 0/20 0.82413
stage 33/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:19 val_accuracy: 0.82815  early_stopping: 0/20 0.82815
stage 34/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.82612  early_stopping: 1/20 0.82815
stage 35/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.82837  early_stopping: 0/20 0.82837
stage 36/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.82768  early_stopping: 1/20 0.82837
stage 37/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.83363  early_stopping: 0/20 0.83363
stage 38/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.82684  early_stopping: 1/20 0.83363
stage 39/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.83497  early_stopping: 0/20 0.83497
stage 40/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.83908  early_stopping: 0/20 0.83908
stage 41/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.83861  early_stopping: 1/20 0.83908
stage 42/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:20 val_accuracy: 0.84163  early_stopping: 0/20 0.84163
stage 43/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.84017  early_stopping: 1/20 0.84163
stage 44/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.84144  early_stopping: 2/20 0.84163
stage 45/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.84219  early_stopping: 0/20 0.84219
stage 46/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.85063  early_stopping: 0/20 0.85063
stage 47/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.84509  early_stopping: 1/20 0.85063
stage 48/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.85661  early_stopping: 0/20 0.85661
stage 49/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.85188  early_stopping: 1/20 0.85661
stage 50/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.85399  early_stopping: 2/20 0.85661
stage 51/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.86290  early_stopping: 0/20 0.86290
stage 52/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.85091  early_stopping: 1/20 0.86290
stage 53/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.85384  early_stopping: 2/20 0.86290
stage 54/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.85116  early_stopping: 3/20 0.86290
stage 55/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:19 val_accuracy: 0.85813  early_stopping: 4/20 0.86290
stage 56/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:14 val_accuracy: 0.85742  early_stopping: 5/20 0.86290
stage 57/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:17 val_accuracy: 0.85689  early_stopping: 6/20 0.86290
stage 58/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.85798  early_stopping: 7/20 0.86290
stage 59/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.85954  early_stopping: 8/20 0.86290
stage 60/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.85692  early_stopping: 9/20 0.86290
stage 61/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:16 val_accuracy: 0.85371  early_stopping: 10/20 0.86290
stage 62/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:18 val_accuracy: 0.85792  early_stopping: 11/20 0.86290
stage 63/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:14 val_accuracy: 0.85798  early_stopping: 12/20 0.86290
stage 64/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:19 val_accuracy: 0.86168  early_stopping: 13/20 0.86290
stage 65/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7366/7366 0:00:00 0:05:15 val_accuracy: 0.87140  early_stopping: 0/20 0.87140
stage 66/∞ ━━━━╺━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 768/7366 0:04:17 0:00:33 val_accuracy: 0.87140  early_stopping: 0/20 0.87140
```
