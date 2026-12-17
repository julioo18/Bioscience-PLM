# Bioscience-PLM

**Quale rappresentazione di una sostituzione amminoacidica descrive meglio il suo effetto sperimentale?** Confrontiamo TEM-1 e p53 in cinque saggi di [ProteinGym](https://github.com/OATML-Markslab/ProteinGym). Ogni regressore è addestrato e valutato all’interno del proprio saggio. La domanda è se lo stesso confronto fra rappresentazioni dia risultati simili in condizioni diverse.

[Biologia](#1-biologia-e-fitness) · [Dati e struttura](#2-dati-e-struttura) · [Zero-shot](#3-zero-shot) · [Embedding](#4-embedding) · [Ridge e Kernel Ridge](#5-ridge-e-kernel-ridge) · [Regioni di p53](#analisi-regionale-di-p53) · [Uso e riproducibilità](#6-uso-e-riproducibilità)

Il [notebook p53](notebooks/tp53_exploration.ipynb) verifica le predizioni su CPU e mostra i confronti tra modelli. Sono disponibili il [riepilogo delle metriche](results/summary.csv) e le [differenze appaiate su p53](results/tp53/comparisons.csv).

## 1. Biologia e fitness

Una proteina è una catena di amminoacidi (`aa`), detti *residui*, con un verso chimico dall’estremità **N-terminale** (posizione 1) alla **C-terminale** (posizione finale). Il **wild type (WT)** è la sequenza di riferimento. Una sostituzione cambia un singolo residuo: in `H24V`, per esempio, la valina prende il posto dell’istidina alla posizione 24.

Una proteina può contenere più **domini**, regioni con una struttura e una funzione riconoscibili. Le **regioni intrinsecamente disordinate** (IDR) possono assumere diverse conformazioni.

**TEM-1** è una beta-lattamasi globulare con [due domini strutturali](https://pubmed.ncbi.nlm.nih.gov/1544485/). Può inattivare l’ampicillina e proteggere *E. coli*. In questo saggio una fitness maggiore corrisponde a una migliore prestazione del batterio sotto antibiotico. Una protezione compromessa può ridurne la crescita. La crescita dipende da più fattori, tra cui catalisi, stabilità e quantità di enzima. Da sola non identifica il meccanismo, la patogenicità o la capacità dell’antibiotico di uccidere. Il nostro obiettivo è prevedere gli effetti delle sostituzioni in entrambe le direzioni.

**p53**, codificata dal gene **TP53**, partecipa al controllo della proliferazione cellulare. I tre saggi [Giacomelli](https://pmc.ncbi.nlm.nih.gov/articles/PMC6168352/) coprono l’intera sequenza (1–393, R72) e differiscono per trattamento o presenza della p53 endogena (*WT* e *Null* descrivono il contesto cellulare). [Kotler](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA473655) campiona solo siti del dominio di legame al DNA (**DBD**), con un riferimento diverso (P72). I punteggi descrivono il comportamento nel rispettivo esperimento e non classificano la patogenicità clinica delle varianti.

## 2. Dati e struttura

Il *deep mutational scanning* (DMS) misura tante varianti in parallelo. I cambiamenti nei conteggi delle varianti durante la selezione forniscono una misura del loro effetto. Usiamo lo [ZIP pubblicato](data/raw/proteingym_substitutions.zip) con sostituzione (`mutant`), sequenza modificata (`mutated_sequence`), misura continua (`DMS_score`) e classe derivata (`DMS_score_bin`). La regressione usa il punteggio continuo.

| Saggio | Taxon | Fenotipo | Regione mutata | Varianti | Siti osservati | Lunghezza WT | MSA $N_{\text{eff}}/L$ | Soglia binaria |
|---|---|---|---|---:|---:|---:|---:|---|
| TEM-1 Stiffler | Prokaryote | OrganismalFitness | 24–286 | 4.996 | 263 | 286 | 178,0 (High) | Mediana −1,1595 |
| p53 WT Nutlin | Human | OrganismalFitness | 1–393 | 7.467 | 393 | 393 | 0,39 (Low) | Manuale −1 |
| p53 Null Nutlin | Human | OrganismalFitness | 1–393 | 7.467 | 393 | 393 | 0,39 (Low) | Mediana 0,0444 |
| p53 Null Etoposide | Human | OrganismalFitness | 1–393 | 7.467 | 393 | 393 | 0,39 (Low) | Manuale −0,5 |
| p53 Kotler | Human | OrganismalFitness | 102–292 | 1.048 | 190 | 393 | 0,37 (Low) | Manuale 1 |

Il *taxon* indica l’origine biologica e il fenotipo la proprietà misurata. La colonna `MSA_Neff_L` del catalogo riassume la profondità dell’allineamento multiplo di sequenze (MSA), tenendo conto della ridondanza. Non misura direttamente la conservazione né il numero di omologhi visti nel pretraining.

Per [Stiffler et al.](https://ranganathanlab.org/wp-content/uploads/2018/03/Stiffler_Ranganathan.pdf) la condizione è 2.500 µg/mL di ampicillina. I siti vanno da 24 a 286 e manca `H24A`. Lo score è il logaritmo in base 10 del rapporto fra arricchimento della variante e del WT. Vicino a zero significa prestazione simile al WT, negativo inferiore, positivo superiore. Zero non significa assenza di crescita. Il punteggio non è una percentuale di sopravvivenza.

Per p53 lo zero non ha un significato universale. La classe 0 non implica automaticamente perdita di funzione. Il [sottoinsieme dei metadati](data/processed/tp53/reference.csv) conserva soglie e direzione originaria dei [saggi ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/62eab5b3c83a3727b5b57bfbe377b24ef7545ccc/reference_files/DMS_substitutions.csv). Il target distribuito è già orientato.

Il [catalogo dei saggi](src/bioscience_plm/studies.py) associa ogni esperimento ai suoi file. I percorsi storici di TEM-1 restano validi.

| Percorso | Contenuto |
|---|---|
| [src/bioscience_plm](src/bioscience_plm/) | Moduli Python comuni e verifica dei risultati |
| [configs](configs/) | Checkpoint, revisioni e [percorsi storici](configs/artifact-paths.json) |
| [data/processed](data/processed/) | Fold fissi di TEM-1 e [p53](data/processed/tp53/) |
| [features](features/) | Embedding del WT e delle varianti |
| [results](results/) | [Zero-shot TEM-1](results/zero_shot/), [supervised TEM-1](results/supervised/), [zero-shot p53](results/tp53/zero_shot/) e [supervised p53](results/tp53/supervised/) |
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

ESM-C supera ESM-2 650M nei quattro saggi p53. Il vantaggio è più evidente su WT Nutlin. Il limite inferiore dell’intervallo è vicino a zero per Null Etoposide e l’intervallo comprende lo zero per Kotler e [TEM-1](results/zero_shot/esmc/comparison.json).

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

![Spearman OOF delle sette rappresentazioni sui cinque saggi](results/ridge_comparison.png)

Il [CSV](results/summary.csv) separa media e deviazione standard campionaria sui cinque fold dalla metrica aggregata su tutte le predizioni. Per le regressioni include RMSE e MAE, errori sulla scala del saggio. La [Kernel Ridge RBF su TEM-1](results/supervised/krr_rbf/metrics.json) raggiunge 0,7701 su sito + delta contro 0,7605 di Ridge.

Con [Ridge](results/contrasts.csv), la finestra ±20 rispetto al solo sito guadagna 0,0403 in Spearman OOF su Null Etoposide e perde 0,1016 su TEM-1 e 0,0304 su Kotler. Per Kotler l’intervallo comprende lo zero. Nei tre Giacomelli aggiungere la media globale a sito + delta migliora Spearman in cinque fold su cinque.

![Spearman OOF di Ridge e Kernel Ridge nelle 28 coppie saggio e rappresentazione di p53](results/tp53/krr_comparison.png)

**KRR supera Ridge in 25 confronti su 28.** In 19 l’intero intervallo al 95% della differenza è positivo. I tre cali riguardano le finestre di Kotler, dove γ raggiunge il minimo della griglia in 5 fold su 15. La media globale da sola guadagna di più passando a KRR in tutti e quattro i saggi, ma resta sotto le migliori rappresentazioni.

Tra i regressori, KRR con sito + delta + globale raggiunge il massimo su WT Nutlin (0,8327), Null Nutlin (0,6517) e Kotler (0,6755). Su Null Etoposide la finestra ±20 precede di poco la combinazione completa (0,6452 contro 0,6434). Su Kotler il valore più alto fra tutti i metodi è di ESM-C zero-shot (0,6951).

**Come leggere gli intervalli.** Per zero-shot e regressori usiamo un bootstrap appaiato per posizione con 2.000 ripetizioni e seed 0. Estraiamo con ripetizione tanti siti quanti ne ha il saggio. Ogni sito porta tutte le sue sostituzioni per entrambi i metodi. Le predizioni restano fisse. I percentili 2,5 e 97,5 delle differenze descrivono la sensibilità alla composizione dei siti. Gli intervalli sono esplorativi, senza correzione per confronti multipli. Non misurano la variabilità del training o delle repliche di laboratorio.

I saggi di p53 non sono proteine indipendenti. La valutazione su siti esclusi dal training non misura il trasferimento di un regressore a proteine nuove. Una finestra lungo la sequenza non identifica i vicini tridimensionali. Questi confronti non isolano l’effetto della struttura o della storia evolutiva.

### Analisi regionale di p53

**Il vantaggio della finestra cambia dentro e fuori dal DBD?** Nei Giacomelli separiamo le predizioni OOF di Ridge in base alla posizione mutata. Ricalcoliamo i ranghi in ciascuna regione e definiamo **Δρ = ρ(finestra ±20) − ρ(sito)**. Un contrasto positivo indica un vantaggio maggiore fuori dal DBD.

Manteniamo [95–292](https://www.nature.com/articles/s41392-025-02549-5) come nel notebook originario. Ripetiamo il calcolo con [102–292](https://pmc.ncbi.nlm.nih.gov/articles/PMC3499055/), altra definizione pubblicata. Cambiano gruppo sette siti. Kotler copre solo 190 siti tra 102 e 292 e manca il 103, quindi manca il gruppo esterno.

| Saggio | Δρ dentro 95–292 | Δρ fuori | Fuori − dentro [IC 95%] | Fuori − dentro con 102–292 [IC 95%] |
|---|---:|---:|---:|---:|
| WT Nutlin | +0,0046 | +0,0580 | +0,0534 [−0,0149, +0,1210] | +0,0476 [−0,0252, +0,1156] |
| Null Nutlin | +0,0085 | +0,0555 | +0,0469 [−0,0280, +0,1187] | +0,0496 [−0,0257, +0,1240] |
| Null Etoposide | −0,0119 | +0,1272 | **+0,1391 [+0,0446, +0,2248]** | **+0,1366 [+0,0495, +0,2281]** |

Ricampioniamo i siti separatamente nelle due regioni e calcoliamo il contrasto in ogni ripetizione. Solo in **Null Etoposide** l’intervallo del contrasto esclude lo zero con entrambi i confini. È un’analisi esplorativa su [predizioni esistenti](results/tp53/regions.csv). Le finestre possono attraversare il confine e la parte esterna include anche il dominio strutturato di tetramerizzazione. Il risultato da solo non dimostra un effetto del disordine.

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
  --tp53-comparisons results/tp53_repeat.csv
python -m bioscience_plm.tp53_regions --output results/tp53_regions_repeat.csv
python -m unittest discover -s tests -v
```

`bioscience-plm` è il comando principale. `tem1` resta disponibile per gli script storici. Per consultare i notebook, scegliere il kernel della venv.

```bash
uv --no-config pip install -e '.[notebooks]' -c requirements-baseline.txt biopython requests jupyter
jupyter notebook notebooks/tp53_exploration.ipynb
```

I notebook TEM-1 conservano [esplorazione](notebooks/tem1_exploration.ipynb) e [confronto supervisionato](notebooks/tem1_supervised_exploration.ipynb). Il [notebook Colab p53](notebooks/colab_run_dms.ipynb) legge gli output per impostazione predefinita. Con `REPLAY = True` ripete la [replica ESM-2 e Ridge](results/tp53/provenance.json) in un’area temporanea. `RUN_ESMC` e `RUN_KRR` abilitano i due confronti aggiuntivi.

Il notebook ricalcola KRR su CPU per ciascun saggio. Nel [run locale Giacomelli](results/tp53/supervised/wt_nutlin/krr_rbf/metrics.json) abbiamo condiviso le decomposizioni delle matrici tra i tre saggi, in FP64 su CPU e RTX 3090. Scelta dei parametri e stima finale restano separate per saggio. [Kotler](results/tp53/supervised/kotler_2018/krr_rbf/metrics.json) usa solo la CPU per KRR.

Per ESM-C usare un ambiente separato con i [vincoli SDK](requirements-esmc.txt). Il notebook cerca `.venv-esmc/bin/python` oppure il percorso specificato in `ESMC_PYTHON`.

```bash
uv --no-config venv --python 3.12 .venv-esmc
uv --no-config pip install --python .venv-esmc/bin/python --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1' 'torchvision==0.22.1'
uv --no-config pip install --python .venv-esmc/bin/python -e '.[esmc]' -c requirements-esmc.txt
.venv-esmc/bin/python -m unittest discover -s tests -p test_esmc.py -v
```
