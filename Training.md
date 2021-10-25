# Training

## frak2021

The training used the same data sets for training and evaluation as a previous training which was done with Tesseract.

It was done the latest kraken code plus additional fixes for a division by null and multithreading.

```
nohup time ketos train -t list.train -e list.eval -o frak2021_gpu -d cuda:0 | tee -a frak2021_gpu.log
nohup: Eingabe wird ignoriert und leite Standardfehlerausgabe auf Standardausgabe umgeleitet
Building training set
Building validation set
[52.2009] alphabet mismatch: chars in training set only: {'~', 'ὐ', 'ő', 'À', 'χ', '₆', 'Ò', 'ῳ', 'ï', 'ḡ', 'ώ', 'ἄ', 'μ', 'ϋ', '☛', 'Ἰ', 'φ', 'ō', 'ἰ', 'ξ', '͗', '№', '⅚', 'đ', 'ύ', 'ϖ', 'ὀ', 'Φ', 'Δ', '_', 'ϰ', 'ђ', 'ἀ', 'Τ', 'ᴐ', 'κ', 'Ó', 'Α', 'È', 'Ⅎ', 'ἐ', 'É', 'Ô', 'ὰ', '+', 'ϟ', '‣', 'Ž', 'η', '▲', 'Β', 'ί', '⅓', 'ž', 'Š', '⏓', 'ὁ', 'ό', '±', 'ά', 'ψ', '₈', 'î', '♂', '∙', 'θ', 'ⅎ', 'ℳ', 'Ç', 'є', 'ῆ', 'ϑ', '₄', 'ϱ', '✤', 'ὸ', '♀', '⅔', 'Ἀ', 'δ', 'ὴ', 'ἑ', 'ɔ', 'ζ', '᾽', 'ὶ', 'ì', 'ʞ', '⅙', '☚', '‛', '℔', 'ή'} (not included in accuracy test during training) 
[52.2010] alphabet mismatch: chars in validation set only: {'ϊ'} (not trained) 
Initializing model ✓
stage 1/∞
Accuracy report (1) 0.9612 1625450 63133
stage 2/∞
Accuracy report (2) 0.9604 1625450 64311
stage 3/∞
Accuracy report (3) 0.9578 1625450 68579
stage 4/∞
Accuracy report (4) 0.9519 1625450 78227
stage 5/∞
Accuracy report (5) 0.9428 1625450 92982
stage 6/∞
Accuracy report (6) 0.9421 1625450 94036
Moving best model frak2021_gpu_1.mlmodel (0.9611597061157227) to frak2021_gpu_best.mlmodel
154547.59user 1537.72system 29:15:33elapsed 148%CPU (0avgtext+0avgdata 5916304maxresident)k
385328inputs+453328outputs (68102177major+26511973minor)pagefaults 0swaps
```