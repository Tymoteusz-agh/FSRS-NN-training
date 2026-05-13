# C-NN Demo

Paczka zawiera uproszczony projekt C-NN, probke danych `neuro_fsrs_v2_sample.bin`, binarke `C-NN.exe` oraz najlepszy checkpoint `v2_full2/best`.

## Rozpakowanie

```powershell
Expand-Archive .\C-NN_demo.zip -DestinationPath .\C-NN_demo_unpacked -Force
cd .\C-NN_demo_unpacked\C-NN_demo
```

## Test / benchmark najlepszego checkpointa

Pelny benchmark na sample:

```powershell
.\bin\C-NN.exe --eval --data .\data\neuro_fsrs_v2_sample.bin --checkpoint .\checkpoints\v2_full2\best\checkpoint.bin
```

Szybki test tylko na 1000 sekwencji:

```powershell
.\bin\C-NN.exe --eval --data .\data\neuro_fsrs_v2_sample.bin --checkpoint .\checkpoints\v2_full2\best\checkpoint.bin --max-seqs 1000
```

Program wypisze sredni loss, recall accuracy, grade accuracy i predkosc w sekwencjach/s.

## Trening nowego modelu na sample

Krotki trening demonstracyjny:

```powershell
.\bin\C-NN.exe --data .\data\neuro_fsrs_v2_sample.bin --epochs 3 --lr 0.001 --log-every 100 --max-seqs-per-epoch 1000
```

Trening po calym sample:

```powershell
.\bin\C-NN.exe --data .\data\neuro_fsrs_v2_sample.bin --epochs 3 --lr 0.001 --log-every 2000
```