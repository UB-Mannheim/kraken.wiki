# Training of kraken model for German newspapers

## Ground Truth

**Deutscher Reichsanzeiger**  
Ground truth for German newspaper "Deutscher Reichsanzeiger und Preußischer Staatsanzeiger" (1819–1945)   
Dataset: [https://github.com/UB-Mannheim/reichsanzeiger-gt](https://github.com/UB-Mannheim/reichsanzeiger-gt)

**Austrian Newspapers**  
NewsEye / READ OCR training dataset from Austrian Newspapers (1864–1911)  
Dataset: [https://github.com/UB-Mannheim/AustrianNewspapers](https://github.com/UB-Mannheim/AustrianNewspapers)

**Neue Zürcher Zeitung**  
Ground truth for swiss newspaper "Neue Zürcher Zeitung" (1780–1947)  
Dataset: [https://github.com/UB-Mannheim/NZZ-black-letter-ground-truth](https://github.com/UB-Mannheim/NZZ-black-letter-ground-truth)

(based on STRÖBEL, Phillip; CLEMATIDE, Simon.
Improving OCR of black letter<br>
in historical newspapers: the unreasonable effectiveness of HTR models on low-resolution images. 2019.)

**Hakenkreuzbanner**  
Ground truth for a political newspaper of the Mannheim region (1931–1945)   
Dataset: [https://github.com/UB-Mannheim/hkb-gt](https://github.com/UB-Mannheim/hkb-gt)


## Preparing data for training

```
git clone https://github.com/UB-Mannheim/reichsanzeiger-gt
git clone https://github.com/UB-Mannheim/AustrianNewspapers
git clone https://github.com/UB-Mannheim/NZZ-black-letter-ground-truth
git clone https://github.com/UB-Mannheim/hkb-gt

./reichsanzeiger-gt/data/download_images.sh
mv -r ./reichsanzeiger-gt/data/images/* ./reichsanzeiger-gt/data/reichsanzeiger-1820-1939/GT-PAGE
./hkb-gt/data/download_images_to_page.sh

fdfind -a --full-path './reichsanzeiger-gt/data/reichsanzeiger-1820-1939/' -e xml >> german_newspapers.list
fdfind -a --full-path './NZZ-black-letter-ground-truth/data' -e xml >> german_newspapers.list 
fdfind -a --full-path './AustrianNewspapers/data' -e xml >> german_newspapers.list 
fdfind -a --full-path './hkb-gt/data' -e xml >> german_newspapers.list

shuf < german_newspapers.list | shuf > shuf_german_newspapers.list

export OMP_NUM_THREADS=1
```

## Training with basemodel
Download basemodel german_print
```
wget https://ub-backup.bib.uni-mannheim.de/~stweil/tesstrain/kraken/german_print/german_print_best.mlmodel
```
Creating an [apache arrow](https://arrow.apache.org/) file with ketos -> german_newspapers.arrow is about 4 GB in size
```
time ketos compile --format-type xml --files ./shuf_german_newspapers.list  --workers 12 -o ./german_newspapers.arrow
```
```
Extracting lines ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 236003/236003 -:--:-- -:--:--
Output file written to ./german_newspapers.arrow
ketos compile --format-type xml --files ./shuf_german_newspapers.list  12 -o   25965,31s user 14011,24s system 1173% cpu 56:45,47 total
```