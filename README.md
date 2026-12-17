# Bioscience-PLM

**Quale rappresentazione di una sostituzione amminoacidica descrive meglio il suo effetto sperimentale?** Confrontiamo quattro proteine in otto saggi di [ProteinGym](https://github.com/OATML-Markslab/ProteinGym). Ogni regressore è addestrato e valutato nel proprio saggio. Con CYP2C9 possiamo anche cambiare il fenomeno misurato tenendo fisse le varianti valutate.

[Biologia](#1-biologia-e-fitness) · [Dati](#2-dati-e-struttura) · [Zero-shot](#3-zero-shot) · [Embedding](#4-embedding) · [Regressori](#5-ridge-e-kernel-ridge) · [Risultati](#confronto-fra-otto-saggi) · [CALM1 e CYP2C9](#calm1-e-cyp2c9) · [p53](#analisi-regionale-di-p53) · [Uso](#6-uso-e-riproducibilità)

**Per una prima lettura** bastano le [due heatmap generali](#confronto-fra-otto-saggi), disponibili anche nel [notebook](notebooks/human_phenotypes.ipynb). Le analisi per singola proteina sono facoltative.

## 1. Biologia e fitness

Una proteina è una catena di amminoacidi (`aa`), detti *residui*, con un verso chimico dall’estremità **N-terminale** (posizione 1) alla **C-terminale** (posizione finale). Il **wild type (WT)** è la sequenza di riferimento. Una sostituzione cambia un singolo residuo: in `H24V`, per esempio, la valina prende il posto dell’istidina alla posizione 24.

Una proteina può contenere più **domini**, regioni con una struttura e una funzione riconoscibili. Le **regioni intrinsecamente disordinate** (IDR) possono assumere diverse conformazioni.

**TEM-1** è una beta-lattamasi globulare con [due domini strutturali](https://pubmed.ncbi.nlm.nih.gov/1544485/). Può inattivare l’ampicillina e proteggere *E. coli*. In questo saggio una fitness maggiore corrisponde a una migliore prestazione del batterio sotto antibiotico. Una protezione compromessa può ridurne la crescita. La crescita dipende da più fattori, tra cui catalisi, stabilità e quantità di enzima. Da sola non identifica il meccanismo, la patogenicità o la capacità dell’antibiotico di uccidere. Il nostro obiettivo è prevedere gli effetti delle sostituzioni in entrambe le direzioni.

**p53**, codificata dal gene **TP53**, partecipa al controllo della proliferazione cellulare. I tre saggi [Giacomelli](https://pmc.ncbi.nlm.nih.gov/articles/PMC6168352/) coprono l’intera sequenza (1–393, R72) e differiscono per trattamento o presenza della p53 endogena (*WT* e *Null* descrivono il contesto cellulare). [Kotler](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA473655) campiona solo siti del dominio di legame al DNA (**DBD**), con un riferimento diverso (P72). I punteggi descrivono il comportamento nel rispettivo esperimento e non classificano la patogenicità clinica delle varianti.

Per la **calmodulina** ([Weile et al.](https://doi.org/10.15252/msb.20177908)) si misura quanto la proteina umana sostiene la crescita del lievito. Per **CYP2C9** ([Amorosi et al.](https://pubmed.ncbi.nlm.nih.gov/34314704/)) si misurano l'attività dell'enzima nel lievito e la sua abbondanza in cellule umane. Cambiano quindi sia la proprietà osservata sia il sistema cellulare.

## 2. Dati e struttura

Il *deep mutational scanning* (DMS) misura tante varianti in parallelo. I cambiamenti nei conteggi delle varianti durante la selezione forniscono una misura del loro effetto. Usiamo lo [ZIP pubblicato](data/raw/proteingym_substitutions.zip) con sostituzione (`mutant`), sequenza modificata (`mutated_sequence`), misura continua (`DMS_score`) e classe derivata (`DMS_score_bin`). La regressione usa il punteggio continuo.

| Saggio | Taxon | Fenotipo | Regione mutata | Varianti | Siti osservati | Lunghezza WT | MSA $N_{\text{eff}}/L$ | Soglia binaria |
|---|---|---|---|---:|---:|---:|---:|---|
| TEM-1 Stiffler | Prokaryote | OrganismalFitness | 24–286 | 4.996 | 263 | 286 | 178,0 (High) | Mediana −1,1595 |
| p53 WT Nutlin | Human | OrganismalFitness | 1–393 | 7.467 | 393 | 393 | 0,39 (Low) | Manuale −1 |
| p53 Null Nutlin | Human | OrganismalFitness | 1–393 | 7.467 | 393 | 393 | 0,39 (Low) | Mediana 0,0444 |
| p53 Null Etoposide | Human | OrganismalFitness | 1–393 | 7.467 | 393 | 393 | 0,39 (Low) | Manuale −0,5 |
| p53 Kotler | Human | OrganismalFitness | 102–292 | 1.048 | 190 | 393 | 0,37 (Low) | Manuale 1 |
| CALM1 Weile | Human | OrganismalFitness | 2–149 | 1.813 | 148 | 149 | 190,8 (High) | Mediana 0,8728 |
| CYP2C9 attività | Human | Binding | 1–490 | 6.142 | 477 | 490 | 165,5 (High) | Mediana 0,5476 |
| CYP2C9 abbondanza | Human | Expression | 2–490 | 6.370 | 486 | 490 | 165,5 (High) | Mediana 0,7723 |

Il *taxon* indica l’origine biologica e il fenotipo la proprietà misurata. La colonna `MSA_Neff_L` del catalogo riassume la profondità dell’allineamento multiplo di sequenze (MSA), tenendo conto della ridondanza. Non misura direttamente la conservazione né il numero di omologhi visti nel pretraining.

Per [Stiffler et al.](https://ranganathanlab.org/wp-content/uploads/2018/03/Stiffler_Ranganathan.pdf) la condizione è 2.500 µg/mL di ampicillina. I siti vanno da 24 a 286 e manca `H24A`. Lo score è il logaritmo in base 10 del rapporto fra arricchimento della variante e del WT. Vicino a zero significa prestazione simile al WT, negativo inferiore, positivo superiore. Zero non significa assenza di crescita. Il punteggio non è una percentuale di sopravvivenza.

Per p53 lo zero non ha un significato universale. La classe 0 non implica automaticamente perdita di funzione. Il [sottoinsieme dei metadati](data/processed/tp53/reference.csv) conserva soglie e direzione originaria dei [saggi ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/62eab5b3c83a3727b5b57bfbe377b24ef7545ccc/reference_files/DMS_substitutions.csv). Il target distribuito è già orientato.

Il [catalogo dei saggi](src/bioscience_plm/studies.py) associa ogni esperimento ai suoi file. I percorsi storici di TEM-1 restano validi.

| Percorso | Contenuto |
|---|---|
| [src/bioscience_plm](src/bioscience_plm/) | Moduli Python comuni e verifica dei risultati |
| [configs](configs/) | Checkpoint, revisioni e [percorsi storici](configs/artifact-paths.json) |
| [data/processed](data/processed/) | Fold per posizione e [metadati CALM1 e CYP2C9](data/processed/human_reference.csv) |
| [features](features/) | Embedding del WT e delle varianti |
| [results](results/) | TEM-1 ([zero-shot](results/zero_shot/), [supervised](results/supervised/)), [p53](results/tp53/), [CALM1](results/calm1/) e [CYP2C9](results/cyp2c9/) |
| [notebooks](notebooks/) | Esplorazione, presentazione e replica Colab |

## 3. Zero-shot

Un *protein language model* (pLM) impara regolarità dalle sequenze. Verifichiamo se le sostituzioni meno compatibili con queste regolarità tendano ad avere punteggi sperimentali inferiori. Con *masked marginals* si nasconde il sito nel WT e si confrontano le probabilità dei due residui nello stesso contesto.

```text
score = ln P(alternativa | WT mascherato) − ln P(originale | WT mascherato)
```

Un valore positivo indica preferenza per l’alternativa. Un valore negativo indica preferenza per l’originale, senza dimostrare perdita di funzione. *Zero-shot* esclude l’addestramento sulle etichette del saggio. Nel pretraining potrebbero esserci la proteina o suoi omologhi. Il modello non riceve le condizioni sperimentali.

La correlazione **Spearman ρ** misura l’accordo fra graduatorie. Una correlazione di 0,73 non equivale al 73% di predizioni corrette. La tabella riporta ρ sul saggio completo, con [ESM-2](configs/esm2-scale.json) ed [ESM-C](configs/esmc-scale.json) su RTX 3090 in FP32 con TF32 disabilitato.

| Saggio | ESM-2 35M | ESM-2 150M | ESM-2 650M | ESM-C 600M | ESM-C − 650M [IC 95%] |
|---|---:|---:|---:|---:|---:|
| TEM-1 | 0,5567 | 0,6605 | 0,7315 | 0,7364 | +0,0049 [−0,0138, +0,0261] |
| WT Nutlin | −0,1744 | 0,3621 | 0,4002 | 0,4782 | +0,0781 [+0,0452, +0,1103] |
| Null Nutlin | −0,1449 | 0,2897 | 0,4043 | 0,4395 | +0,0352 [+0,0062, +0,0643] |
| Null Etoposide | −0,1461 | 0,3143 | 0,4323 | 0,4607 | +0,0283 [+0,0002, +0,0546] |
| Kotler | 0,1082 | 0,6284 | 0,6781 | 0,6951 | +0,0169 [−0,0294, +0,0594] |
| CALM1 | — | 0,1950 | 0,2116 | 0,2523 | +0,0407 [−0,0075, +0,0932] |
| CYP2C9 attività | — | 0,6787 | 0,6789 | 0,6224 | −0,0564 [−0,0814, −0,0342] |
| CYP2C9 abbondanza | — | 0,6247 | 0,6345 | 0,5939 | −0,0406 [−0,0585, −0,0232] |

ESM-C supera ESM-2 650M nei quattro saggi p53, mentre su entrambi i saggi CYP2C9 prevale ESM-2 650M. L’intervallo comprende lo zero per Kotler, CALM1 e [TEM-1](results/zero_shot/esmc/comparison.json). Il trattino indica un modello non valutato.

I [grafici](results/zero_shot/esm2/650m/correlation.png) mostrano punteggi e ranghi. Il [profilo](results/zero_shot/esm2/650m/position_profile.png) riporta le medie per sito. La GPU accelera il calcolo. Una dimensione maggiore non garantisce prestazioni migliori.

Su TEM-1 i [valori esterni ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv) sono 0,735 per ESM-C e 0,731 per ESM-2 650M. Per ESM-2 3B e 15B riportiamo solo i valori esterni 0,589 e 0,430.

## 4. Embedding

Un embedding è un vettore numerico. Il modulo [embeddings.py](src/bioscience_plm/embeddings.py) usa ESM-2 150M congelato e rappresenta ogni sequenza mutata. L’estrazione può usare la GPU. I vettori sono conservati in FP16. Le medie escludono i token speciali.

- **Sito** è il vettore del residuo mutato, con 640 componenti e informazioni di contesto.
- **Finestra** è la media entro ±5, ±10 o ±20 residui, limitata ai bordi della sequenza.
- **Globale** è la media di tutti i residui della sequenza mutata.
- **Delta** è la differenza tra il vettore del sito mutato e quello del WT nello stesso sito. La concatenazione sito + delta ha 1.280 componenti. Con la media globale diventano 1.920.

Il controllo *WT-marginals* usa il WT **senza mascheramento**. È distinto dal controllo mascherato. I tre Giacomelli condividono WT, varianti, fold, embedding e score zero-shot, ma hanno target e regressori distinti. Kotler usa un riferimento differente al residuo 72 e feature separate.

## 5. Ridge e Kernel Ridge

**Ridge** combina linearmente le feature. **Kernel Ridge (KRR)** con kernel RBF consente relazioni non lineari. Su p53 confrontiamo i due regressori per ciascuna delle sette rappresentazioni ESM-2 150M. Cambia il regressore, restano fissi i cinque fold per posizione.

Ogni sito compare nel test una sola volta. Nel training esterno, `GroupKFold(4)` separa ancora per sito. In ogni split interno stimiamo `StandardScaler` sul solo training. Scegliamo i parametri con il minimo errore quadratico medio di validazione, dando pari peso ai quattro split. Ridge sceglie la regolarizzazione α. KRR sceglie anche γ, che controlla quanto rapidamente cala la somiglianza con la distanza (11 valori di α × 7 di γ). Ristimiamo il modello sul training esterno e raccogliamo una predizione fuori training (*out of fold*, OOF) per variante.

### Confronto fra otto saggi

Ogni colonna rappresenta un saggio. Le due heatmap condividono la scala di Spearman sul saggio completo. Per i regressori si usano le predizioni OOF riunite. Il **grassetto** evidenzia il massimo fra le righe mostrate, senza implicare significatività statistica.

**Quanto conta la rappresentazione?** A parità di regressore, aggiungere il delta al sito migliora Ridge in tutti gli otto saggi. Aggiungere anche la media globale aiuta nei tre Giacomelli e nei due CYP2C9, penalizza CALM1 e dà una [differenza incerta](results/contrasts.csv) su TEM-1 e Kotler.

![Spearman OOF di Ridge sulle sette rappresentazioni per ciascun saggio](results/ridge_all_assays.png)

**Quanto conta il metodo?** Confrontiamo tre modelli zero-shot mascherati e due regressori sulla stessa rappresentazione, sito + delta. KRR supera Ridge negli otto saggi. Il vantaggio cambia da saggio a saggio e riguarda soltanto quattro proteine.

![Spearman di ESM-2 150M e 650M, ESM-C 600M, Ridge e KRR sui saggi completi](results/methods_all_assays.png)

Il [riepilogo](results/summary.csv) distingue Spearman aggregato da media e deviazione standard sui fold e riporta anche RMSE e MAE per i regressori. Una media fra residui vicini lungo la sequenza non identifica i vicini tridimensionali.

**Intervalli al 95%.** Nel bootstrap appaiato estraiamo con ripetizione tanti siti quanti ne ha il saggio. Ogni sito porta tutte le sue varianti per entrambi i metodi. I percentili 2,5 e 97,5 delle differenze su 2.000 ripetizioni (seed 0) descrivono la sensibilità alla composizione dei siti, a predizioni fisse. Gli intervalli sono esplorativi, senza correzione per confronti multipli. Non misurano la variabilità del training, delle repliche di laboratorio o il trasferimento ad altre proteine.

### CALM1 e CYP2C9

**CALM1.** ESM-C raggiunge ρ = 0,252 sul saggio di crescita nel lievito, in accordo con [ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv). Un vantaggio nel lievito può avere un significato diverso nell’organismo umano. È una possibile spiegazione della [difficoltà del saggio](https://pmc.ncbi.nlm.nih.gov/articles/PMC6744288/).

**CYP2C9.** Sulle [4.421 varianti comuni](src/bioscience_plm/cyp2c9.py) a 464 siti, attività e abbondanza hanno ρ = 0,749. ESM-2 650M concorda maggiormente con l’attività (0,686 contro 0,618). I [fold per sito](data/processed/cyp2c9/position_folds.csv) sono condivisi sulle 490 posizioni complessive (seed 0). Restano diversi i sistemi cellulari e i dati di training dei regressori.

<details>
<summary>Perché CALM1 è difficile? Due controlli facoltativi sui dati pubblicati</summary>

**Significato del punteggio e *target sensitivity* (ipercomplementazione).** Nel saggio di complementazione nel lievito di Weile, `0` e `1` corrispondono alle mediane delle varianti con stop prematuro e delle varianti sinonime (comportamento del WT umano). **487 varianti su 1.813** (`26,9%`) superano `1` (*ipercomplementazione*): fanno crescere il lievito meglio della calmodulina umana WT. Un pLM zero-shot valuta però la compatibilità con i vincoli evolutivi naturali — dove su una proteina conservata come CALM1 quasi ogni cambio chimico forte viene penalizzato — creando inversioni nette rispetto al saggio (per esempio `E46P` e `V56K` sono 1ª e 2ª nel saggio con `+1,362` e `+1,342`, ma ricevono score ESM-C sotto mediana: `−11,85` e `−14,86`). Nella scala alternativa pubblicata dagli autori (*flipped*, pensata per rilevare ogni deviazione dal WT in difetto o in eccesso), i valori $y > 1$ diventano $1/y$ (es. `1,25 → 0,80`): a predizioni fisse, ESM-C passa da `0,252` a `0,362` (ESM-2 150M da `0,195` a `0,253`, 650M da `0,212` a `0,267`). Cambia la domanda a cui risponde la graduatoria sperimentale; **il benchmark mantiene il target originale ProteinGym.**

**Somiglianza fra misure dello stesso sito (*same-site agreement*).** Guardando **solo i `DMS_score` sperimentali** (nessun modello ML), in ogni sito con almeno due varianti estraiamo a caso due sostituzioni distinte senza reinserimento: il punteggio della prima va nella lista A e quello della seconda nella lista B, con i siti appaiati nello stesso ordine, poi calcoliamo Spearman fra le due liste (media su 2.000 estrazioni, seed 0; ogni sito idoneo pesa una volta). È una misura sui ranghi di quanto la varianza sia *tra siti* rispetto a *entro sito*: otteniamo `0,093` su CALM1, `0,553` e `0,463` su CYP2C9 e `0,492–0,771` su p53. In linea con [Vieira, Lin e Wilke (2026)](https://doi.org/10.64898/2026.03.08.710389), un segnale *tra siti* molto debole si accompagna a maggiore difficoltà in zero-shot, in `GroupKFold` per posizione e soprattutto nelle finestre 1D (`0,002–0,040` su CALM1), che attenuano l’identità della singola sostituzione. Questo controllo descrive i dati e non separa quanto del risultato dipenda da effetti biologici residuo-specifici o da rumore sperimentale.

Il [modulo facoltativo](src/bioscience_plm/calm1.py) riproduce entrambe le tabelle offline dalla radice con `python -m bioscience_plm.calm1`. Il [CSV ridotto](data/processed/calm1/weile_2017_scores.csv) deriva da [Weile et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5740498/), [Dataset EV1](https://pmc-oa-opendata.s3.amazonaws.com/PMC5740498.1/MSB-13-957-s003.zip) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Abbiamo allineato per `mut` la colonna `screen.score` di `CALM1_scores.csv` e `CALM1_flipped_scores.csv` alle 1.813 varianti ProteinGym, rinominando le colonne. I punteggi imputati o affinati sono esclusi.

</details>

<details>
<summary>Grafici originali di TEM-1 e p53 e dettagli sui regressori</summary>

![Spearman OOF delle sette rappresentazioni su TEM-1 e p53](results/ridge_comparison.png)

Su [TEM-1](results/supervised/krr_rbf/metrics.json) KRR raggiunge 0,7701 contro 0,7605 di Ridge su sito + delta. Con Ridge, la finestra ±20 rispetto al sito guadagna 0,0403 su Null Etoposide e perde 0,1016 su TEM-1 e 0,0304 su Kotler. Per Kotler l’intervallo comprende zero.

![Spearman OOF di Ridge e Kernel Ridge nelle 28 coppie saggio e rappresentazione di p53](results/tp53/krr_comparison.png)

Su p53 KRR supera Ridge in [25 confronti su 28](results/tp53/comparisons.csv). In 19 l’intero intervallo è positivo. KRR con sito + delta + globale raggiunge il massimo fra i regressori su WT Nutlin (0,8327), Null Nutlin (0,6517) e Kotler (0,6755). Su Null Etoposide prevale di poco la finestra ±20 (0,6452 contro 0,6434).

Sugli altri saggi valutiamo KRR solo su sito + delta. La tabella riporta Spearman OOF. L’ultima colonna confronta le due configurazioni Ridge.

| Saggio | KRR sito + delta | Ridge sito + delta | Ridge sito + delta + globale | Δρ aggiungendo la media [IC 95%] |
|---|---:|---:|---:|---:|
| CALM1 | 0,1709 | 0,1340 | 0,1139 | −0,0201 [−0,0364, −0,0058] |
| CYP2C9 attività | 0,7428 | 0,7246 | 0,7438 | +0,0192 [+0,0100, +0,0286] |
| CYP2C9 abbondanza | 0,6892 | 0,6671 | 0,6863 | +0,0192 [+0,0095, +0,0289] |

</details>

### Analisi regionale di p53

<details>
<summary>Effetto della finestra dentro e fuori dal dominio di legame al DNA</summary>

**Il vantaggio della finestra cambia dentro e fuori dal DBD?** Nei Giacomelli separiamo le predizioni OOF di Ridge in base alla posizione mutata. Ricalcoliamo i ranghi in ciascuna regione e definiamo **Δρ = ρ(finestra ±20) − ρ(sito)**. Un contrasto positivo indica un vantaggio maggiore fuori dal DBD.

Manteniamo [95–292](https://www.nature.com/articles/s41392-025-02549-5) come nel notebook originario. Ripetiamo il calcolo con [102–292](https://pmc.ncbi.nlm.nih.gov/articles/PMC3499055/), altra definizione pubblicata. Cambiano gruppo sette siti. Kotler copre solo 190 siti tra 102 e 292 e manca il 103, quindi manca il gruppo esterno.

| Saggio | Δρ dentro 95–292 | Δρ fuori | Fuori − dentro [IC 95%] | Fuori − dentro con 102–292 [IC 95%] |
|---|---:|---:|---:|---:|
| WT Nutlin | +0,0046 | +0,0580 | +0,0534 [−0,0149, +0,1210] | +0,0476 [−0,0252, +0,1156] |
| Null Nutlin | +0,0085 | +0,0555 | +0,0469 [−0,0280, +0,1187] | +0,0496 [−0,0257, +0,1240] |
| Null Etoposide | −0,0119 | +0,1272 | **+0,1391 [+0,0446, +0,2248]** | **+0,1366 [+0,0495, +0,2281]** |

Ricampioniamo i siti separatamente nelle due regioni e calcoliamo il contrasto in ogni ripetizione. Solo in **Null Etoposide** l’intervallo del contrasto esclude lo zero con entrambi i confini. È un’analisi esplorativa su [predizioni esistenti](results/tp53/regions.csv). Le finestre possono attraversare il confine e la parte esterna include anche il dominio strutturato di tetramerizzazione. Il risultato da solo non dimostra un effetto del disordine.

</details>

## 6. Uso e riproducibilità

Dalla radice del progetto con Python 3.11–3.13, preferibilmente 3.12. Per una nuova installazione con CUDA 12.6 usare i comandi seguenti. Per sola CPU sostituire `cu126` con `cpu`. Se la venv esiste già, basta aggiornare il pacchetto in modalità modificabile.

```bash
uv --no-config venv --python 3.12
source .venv/bin/activate
uv --no-config pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1'
uv --no-config pip install -e . -c requirements-baseline.txt
export HF_HOME="$PWD/.cache/huggingface"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
```

Il primo comando controlla checksum, allineamento, fold e metriche su CPU. I due successivi rigenerano i CSV in percorsi nuovi. L’[analisi regionale](src/bioscience_plm/tp53_regions.py) richiede solo i risultati Ridge e i relativi input archiviati, senza riaddestramento.

```bash
bioscience-plm report
bioscience-plm report --output results/summary_repeat.csv --contrasts results/contrasts_repeat.csv \
  --comparisons results/comparisons_repeat.csv
python -m bioscience_plm.tp53_regions --output results/tp53_regions_repeat.csv
python -m unittest discover -s tests -v
```

**Aggiornare le heatmap.** Dopo aver aggiornato `results/summary.csv`, eseguire il comando seguente dalla radice. Il [modulo](src/bioscience_plm/heatmaps.py) legge solo il CSV e rigenera i due PNG generali, mantenendo l’ordine dei saggi. Una combinazione assente appare con un trattino. Per un riepilogo diverso usare `--summary` e per salvare altrove `--output-dir`.

```bash
python -m bioscience_plm.heatmaps
```

Il notebook richiama lo stesso modulo in memoria. Scegliere il kernel della venv. Il comando `tem1` resta disponibile per gli script storici.

```bash
uv --no-config pip install -e '.[notebooks]' -c requirements-baseline.txt biopython requests jupyter
jupyter notebook notebooks/human_phenotypes.ipynb
```

Il [notebook p53](notebooks/tp53_exploration.ipynb) include il confronto regionale. I notebook TEM-1 conservano [esplorazione](notebooks/tem1_exploration.ipynb) e [confronto supervisionato](notebooks/tem1_supervised_exploration.ipynb). Il [notebook Colab p53](notebooks/colab_run_dms.ipynb) legge gli output per impostazione predefinita. Con `REPLAY = True` ripete la [replica ESM-2 e Ridge](results/tp53/provenance.json) in un’area temporanea. `RUN_ESMC` e `RUN_KRR` abilitano i due confronti aggiuntivi.

In modalità replica, il notebook Colab ricalcola KRR su CPU per ciascun saggio. Nel [run locale Giacomelli](results/tp53/supervised/wt_nutlin/krr_rbf/metrics.json) abbiamo condiviso le decomposizioni delle matrici tra i tre saggi, in FP64 su CPU e RTX 3090. Scelta dei parametri e stima finale restano separate per saggio. [Kotler](results/tp53/supervised/kotler_2018/krr_rbf/metrics.json) usa solo la CPU per KRR.

Per ESM-C usare un ambiente separato con i [vincoli SDK](requirements-esmc.txt). Il notebook cerca `.venv-esmc/bin/python` oppure il percorso specificato in `ESMC_PYTHON`.

```bash
uv --no-config venv --python 3.12 .venv-esmc
uv --no-config pip install --python .venv-esmc/bin/python --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1' 'torchvision==0.22.1'
uv --no-config pip install --python .venv-esmc/bin/python -e '.[esmc]' -c requirements-esmc.txt
.venv-esmc/bin/python -m unittest discover -s tests -p test_esmc.py -v
```
