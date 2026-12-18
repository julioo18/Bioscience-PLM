# Bioscience-PLM

**Se cambia un solo amminoacido, un modello che legge la sequenza di una proteina riesce a prevedere l’effetto osservato in laboratorio?**

Nel primo esperimento, su una proteina chiamata TEM-1, abbiamo confrontato due modi di descrivere una sostituzione. Uno si concentrava sul punto modificato, l’altro faceva la media delle descrizioni di quel punto e dei suoi vicini. La media ha peggiorato l’accordo con i dati di laboratorio. Su un’altra proteina, p53, abbiamo trovato un caso in cui la stessa scelta aiutava.

Abbiamo quindi esteso il confronto a **13 esperimenti su 8 proteine** per capire quali risultati si ripetono quando cambiano la proteina e la proprietà misurata. Le [due mappe di calore](#confronto-fra-tredici-saggi) mettono a confronto prima i modi di descrivere una variante, poi i modelli che interpretano quella descrizione.

[Biologia](#1-biologia-e-fitness) · [Dati](#2-dati-e-struttura) · [Zero-shot](#3-zero-shot) · [Embedding](#4-embedding) · [Regressori](#5-ridge-e-kernel-ridge) · [Risultati](#confronto-fra-tredici-saggi) · [CALM1 e CYP2C9](#calm1-e-cyp2c9) · [Gruppo virale](#gruppo-virale-sars-cov-2-influenza-a-ha-e-hiv-1-rev) · [p53](#analisi-regionale-di-p53) · [Uso](#6-uso-e-riproducibilità)

## 1. Biologia e fitness

Una **proteina** è una catena di amminoacidi. Ogni amminoacido nella catena è un *residuo* e la sua posizione è un *sito*. Chiamiamo **wild type (WT)** la sequenza di riferimento. Le varianti che studiamo differiscono dal WT in un singolo sito. Per esempio, nella calmodulina `L33A` indica che alla posizione 33 un’alanina (A) sostituisce la leucina (L).

Un **saggio** è un esperimento che misura una proprietà, il *fenotipo*, in condizioni definite. La stessa proteina può comparire in più saggi. Di un enzima come CYP2C9 possiamo misurare la quantità presente nelle cellule oppure l’attività. Per p53, che aiuta a regolare la proliferazione cellulare, si può osservare che cosa succede cambiando il trattamento delle cellule.

**Di chi è la fitness?** Nel primo saggio, una fitness più alta significa che il batterio *E. coli* cresce meglio in presenza di ampicillina. TEM-1 è una beta-lattamasi, un enzima che può inattivare questo antibiotico. Una sostituzione che indebolisce la protezione può ridurre la crescita. La crescita dipende da più fattori, fra cui quantità, stabilità e attività dell’enzima. Da sola non identifica il meccanismo né misura la patogenicità del batterio o la capacità dell’antibiotico di uccidere.

Per la **calmodulina umana** osserviamo invece la crescita del **lievito**. Un punteggio alto va sempre interpretato rispetto all’organismo, alle condizioni e al riferimento del saggio. Il nostro obiettivo è prevedere sia gli aumenti sia le diminuzioni della prestazione misurata.

<details>
<summary>Quali proprietà e quali regioni sono state studiate?</summary>

Un *dominio* è una regione della proteina con una struttura e spesso una funzione riconoscibili. TEM-1 ha [due domini strutturali](https://pubmed.ncbi.nlm.nih.gov/1544485/). Altre regioni, dette *intrinsecamente disordinate*, possono assumere conformazioni diverse.

Il gene **TP53** contiene le istruzioni per produrre **p53**. I tre saggi [Giacomelli](https://pmc.ncbi.nlm.nih.gov/articles/PMC6168352/) coprono tutti i 393 residui e differiscono per trattamento o presenza della p53 prodotta dalla cellula. Nei nomi dei saggi, *WT* e *Null* indicano rispettivamente la presenza e l’assenza di questa p53. [Kotler](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA473655) copre solo parte del dominio di legame al DNA (DBD). Anche il riferimento al sito 72 cambia, da arginina (R) a prolina (P). I punteggi non classificano la patogenicità clinica delle varianti.

[Weile et al.](https://doi.org/10.15252/msb.20177908) studiano la calmodulina umana nel lievito. [Amorosi et al.](https://pubmed.ncbi.nlm.nih.gov/34314704/) misurano l’attività di CYP2C9 nel lievito e la sua abbondanza in cellule umane. Cambiano sia la proprietà osservata sia il sistema cellulare.

I cinque saggi virali provengono da quattro studi. [Flynn et al.](https://doi.org/10.7554/eLife.77433) studiano la proteasi Mpro. [Starr et al.](https://doi.org/10.1016/j.cell.2020.08.012) distinguono il legame al recettore e l’espressione in superficie del dominio di Spike chiamato RBD. [Doud e Bloom](https://doi.org/10.3390/v8060155) e [Fernandes et al.](https://doi.org/10.1016/j.cell.2016.11.031) studiano rispettivamente l’emoagglutinina (HA) e Rev.

</details>

## 2. Dati e struttura

[ProteinGym](https://github.com/OATML-Markslab/ProteinGym) raccoglie dati pubblicati di *deep mutational scanning* (DMS), esperimenti che misurano molte varianti in parallelo. In un saggio di crescita, per esempio, i conteggi prima e dopo la selezione indicano come cambia la frequenza di ciascuna variante. Da questa variazione si ricava un punteggio.

Nell’[archivio](data/raw/proteingym_substitutions.zip) ogni riga identifica una sostituzione (`mutant`), la sequenza risultante (`mutated_sequence`) e la misura sperimentale (`DMS_score`). Vogliamo prevedere questo valore continuo. La colonna `DMS_score_bin` raggruppa le varianti in due classi secondo una soglia specifica del saggio.

**Perché 393 siti possono dare 7.467 varianti?** Nei tre saggi di Giacomelli su p53, ognuno dei 393 siti ha 19 alternative al residuo originale. Otteniamo quindi 393 × 19 = 7.467 varianti per saggio. Le sequenze sono le stesse nei tre esperimenti. A cambiare sono le misure con cui confrontiamo il modello.

<details>
<summary>I 13 saggi, le regioni, le soglie e il significato dello zero</summary>

Il *taxon* indica l’origine della proteina. La lunghezza è espressa in amminoacidi (aa). La regione indica gli estremi osservati, anche quando mancano siti intermedi. La profondità di un allineamento multiplo di sequenze (MSA) tiene conto della somiglianza fra le sequenze disponibili. Da sola non misura la conservazione di un sito. Per CYP2C9 il catalogo usa `Binding` perché la misura di attività si basa sul legame con una sonda.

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
| SARS-CoV-2 Mpro | Virus | OrganismalFitness | 1–306 | 5.725 | 303 | 306 | 1,14 (Medium) | Manuale 0,5 |
| Spike RBD binding | Virus | Binding | 331–531 | 3.802 | 201 | 1.273* | 1,06 (Medium) | Manuale −0,5 |
| Spike RBD expression | Virus | Expression | 331–531 | 3.798 | 201 | 1.273* | 1,06 (Medium) | Manuale −1 |
| Influenza A HA | Virus | OrganismalFitness | 2–565 | 10.715 | 564 | 565 | 16,0 (Medium) | Mediana −2,2399 |
| HIV-1 Rev | Virus | OrganismalFitness | 1–116 | 2.147 | 113 | 116 | 104,8 (High) | Mediana −0,0674 |

\* La sequenza completa della Spike (1.273 aa) supera il limite di contesto di ESM-2/ESM-C (1.022–1.024 aa). Poiché tutti i 201 siti mutati ricadono nel dominio RBD (`331–531`), entrambi i saggi Spike usano la finestra esplicita centrata di 1.022 residui **`1–1022`** (`--window-policy centered_1022`), salvata nei metadati di zero-shot, embedding e supervisionato.

**TEM-1.** Nel saggio di [Stiffler et al.](https://ranganathanlab.org/wp-content/uploads/2018/03/Stiffler_Ranganathan.pdf), a 2.500 µg/mL di ampicillina sono disponibili 4.996 sostituzioni nei siti 24–286 (manca `H24A`). Il punteggio confronta l’arricchimento della variante con quello del WT su scala logaritmica in base 10. Un valore vicino a zero indica prestazione simile al WT, un valore negativo prestazione inferiore, uno positivo superiore. Zero non significa assenza di crescita. La mediana separa le due classi del dataset e non ha significato clinico.

**p53.** Lo zero della scala continua dipende dal saggio. La classe 0 non implica automaticamente perdita di funzione. I [metadati](data/processed/tp53/reference.csv) conservano soglie e direzione originaria dei [saggi ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/62eab5b3c83a3727b5b57bfbe377b24ef7545ccc/reference_files/DMS_substitutions.csv). Il punteggio distribuito da ProteinGym tiene già conto di questa direzione.

</details>

<details>
<summary>Dove trovare dati, codice, notebook e risultati</summary>

Il [catalogo dei saggi](src/bioscience_plm/studies.py) associa ogni esperimento ai suoi file. I percorsi storici di TEM-1 restano validi.

| Percorso | Contenuto |
|---|---|
| [src/bioscience_plm](src/bioscience_plm/) | Moduli Python comuni e verifica dei risultati |
| [configs](configs/) | Checkpoint, revisioni e [percorsi storici](configs/artifact-paths.json) |
| [data/processed](data/processed/) | Fold per posizione, [metadati umani](data/processed/human_reference.csv) e metadati virali ([SARS-CoV-2](data/processed/viral_reference.csv), [HA e Rev](data/processed/viral_extended_reference.csv)) |
| [features](features/) | Embedding del WT e delle varianti |
| [results](results/) | TEM-1 ([zero-shot](results/zero_shot/), [supervised](results/supervised/)), [p53](results/tp53/), [CALM1](results/calm1/), [CYP2C9](results/cyp2c9/), [Mpro](results/sars2_mpro/), [Spike RBD](results/sars2_spike/), [Influenza A HA](results/infa_ha/) e [HIV-1 Rev](results/hiv1_rev/) |
| [notebooks](notebooks/) | Esplorazione, presentazione e replica Colab |

</details>

## 3. Zero-shot

Un **modello linguistico per proteine** (*protein language model*, pLM) impara leggendo sequenze di amminoacidi. ESM-2 ed ESM-C sono le due famiglie di modelli che confrontiamo. *Zero-shot* significa che il modello affronta il saggio senza aver imparato dai suoi punteggi sperimentali. Durante il preaddestramento può aver incontrato la proteina o sequenze imparentate. Il modello non riceve le condizioni del saggio.

L’ipotesi è che le sostituzioni meno compatibili con le regolarità apprese tendano anche ad avere punteggi sperimentali inferiori.

Nel confronto *masked marginals* si nasconde un residuo del WT. Il modello assegna probabilità ai possibili amminoacidi in quel punto. Confrontiamo l’alternativa e l’originale nello stesso contesto attraverso la differenza dei logaritmi naturali (ln) delle loro probabilità.

```text
score = ln P(alternativa | WT mascherato) − ln P(originale | WT mascherato)
```

| Quantità | Che cosa descrive | Che cosa significa zero |
|---|---|---|
| `DMS_score` | L’esito sperimentale di una variante | Dipende dal saggio. Per TEM-1 indica una prestazione pari al WT. Valori positivi indicano una prestazione superiore e negativi una inferiore. |
| Score del pLM | La preferenza del modello per quella variante | I residui sono equiprobabili. Il segno positivo favorisce l’alternativa, quello negativo l’originale. |
| Spearman ρ | L’accordo fra le due graduatorie delle varianti | Le due graduatorie non mostrano una tendenza complessiva a concordare o a invertirsi. |

**Esempio con valori fittizi.** Il modello assegna alle varianti A, B e C i punteggi −8, −3 e −1. In laboratorio si osservano rispettivamente 0,1, 0,4 e 0,9. L’ordine è identico. Spearman vale +1 anche con tutti gli score del modello negativi. Con l’ordine inverso varrebbe −1. Un valore di 0,73 non equivale al 73% di predizioni corrette.

**Che cosa succede su dati reali?** Nei tre saggi Giacomelli, ESM-2 150M assegna alle stesse sequenze gli stessi punteggi. Eppure ρ varia da 0,290 a 0,362. Il modello vede la sequenza, mentre la misura sperimentale riflette anche le condizioni in cui è stata osservata. **Che cosa possiamo imparare se conosciamo già le misure di alcuni siti?**

<details>
<summary>Risultati zero-shot per saggio e riferimenti esterni</summary>

La tabella riporta Spearman sul saggio completo. In [ESM-2](configs/esm2-scale.json) ed [ESM-C](configs/esmc-scale.json), M indica milioni di parametri. Il trattino indica un modello non valutato. L’ultima colonna riporta la differenza tra le due correlazioni e il suo intervallo di confidenza (IC) al 95%. I calcoli locali sono stati eseguiti su RTX 3090 in FP32 con TF32 disabilitato.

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
| SARS-CoV-2 Mpro | — | 0,0785 | 0,1048 | 0,0114 | −0,0934 [−0,1628, −0,0355] |
| Spike RBD binding | — | −0,0234 | −0,0178 | −0,0376 | −0,0198 [−0,0557, +0,0145] |
| Spike RBD expression | — | 0,0104 | 0,0125 | 0,0098 | −0,0027 [−0,0363, +0,0304] |
| Influenza A HA | — | 0,0636 | 0,5067 | 0,0570 | −0,4497 [−0,5043, −0,3920] |
| HIV-1 Rev | — | 0,1727 | 0,2404 | 0,3926 | +0,1522 [+0,0771, +0,2216] |

Una differenza positiva favorisce ESM-C. Se l’intervallo comprende zero, il segno della differenza resta incerto. Su [TEM-1](results/zero_shot/esmc/comparison.json), per esempio, la differenza osservata è +0,0049 e l’intervallo va da −0,0138 a +0,0261.

Nei [grafici](results/zero_shot/esm2/650m/correlation.png) ogni punto rappresenta una variante. Il grafico dei ranghi mostra il posto occupato nelle due graduatorie. Il [profilo](results/zero_shot/esm2/650m/position_profile.png) riassume le varianti di ogni sito con una media, che può nascondere differenze fra sostituzioni.

Su TEM-1 i [valori esterni ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv) sono 0,735 per ESM-C e 0,731 per ESM-2 650M. Per ESM-2 3B e 15B riportiamo solo i valori esterni 0,589 e 0,430.

</details>

## 4. Embedding

Per rispondere usiamo una seconda informazione prodotta dal pLM. Ogni residuo ha una descrizione numerica, un vettore chiamato **embedding**. Il vettore della posizione 33 della calmodulina, per esempio, dipende sia dall’amminoacido in quel punto sia dal resto della sequenza. Per questo «solo sito» non significa «senza contesto».

Nel confronto supervisionato usiamo ESM-2 150M **congelato**. I suoi parametri restano fissi. Cambiamo il modo di riassumere i vettori e addestriamo un modello separato a stimare il punteggio sperimentale.

| Nome nelle figure | Informazione conservata |
|---|---|
| Sito | La descrizione del sito nella variante. |
| Finestra ±5, ±10 o ±20 | La media dei vettori del sito e dei vicini lungo la sequenza. ±5 indica fino a cinque residui per lato. |
| Media globale | La media dei vettori di tutti i residui nella sequenza osservata dal modello. |
| Sito + delta | Il vettore del sito affiancato alla differenza fra i vettori della variante e del WT in quel sito. |
| Sito + delta + globale | Le due informazioni precedenti con l’aggiunta della media globale. |

Nella finestra la media **sostituisce** il vettore del sito. Con sito + delta lo **conserviamo**. La finestra segue l’ordine della catena. Dopo il ripiegamento della proteina, due residui lontani nella sequenza possono trovarsi vicini nello spazio.

<details>
<summary>Dimensioni dei vettori, riferimenti e controllo senza mascheramento</summary>

Il modulo [embeddings.py](src/bioscience_plm/embeddings.py) conserva i vettori in FP16. Le medie escludono i simboli speciali del modello. Il vettore del sito ha 640 componenti, sito + delta ne ha 1.280 e aggiungendo la media globale si arriva a 1.920.

Il controllo *WT-marginals* usa il WT **senza mascheramento**. È distinto dal controllo mascherato. I tre Giacomelli condividono WT, varianti, fold, embedding e score zero-shot, ma hanno target e regressori distinti. Kotler usa un riferimento differente al residuo 72 e feature separate. Per **Spike RBD** (`1.273 aa`), embedding e `media globale` sono estratti sulla finestra esplicita `1–1022` (`--window-policy centered_1022`), che include per intero i 201 siti mutati (`331–531`).

</details>

## 5. Ridge e Kernel Ridge

Un **regressore** usa gli esempi misurati per imparare a prevedere un numero, qui il `DMS_score`. **Ridge** stima una combinazione lineare delle componenti del vettore. **Kernel Ridge (KRR)** usa la somiglianza fra vettori e può descrivere anche relazioni non lineari.

**Che cosa significa valutare il regressore su siti nuovi?** Le varianti sono divise in cinque gruppi (*fold*) per posizione. Se il sito 33 è nel gruppo di test, tutte le sostituzioni del sito 33 restano fuori dall’addestramento del regressore. A turno ogni gruppo fa da test. Riunendo le predizioni *out of fold* (OOF) otteniamo una previsione per variante. Valutiamo così siti nuovi **della stessa proteina, nello stesso saggio**.

<details>
<summary>Validazione interna e lettura delle metriche</summary>

La scelta dei parametri avviene solo sui dati di addestramento. `GroupKFold(4)` crea quattro suddivisioni interne per posizione. In ciascuna, `StandardScaler` porta le componenti su scale comparabili usando solo i dati di addestramento interni. Il criterio di scelta è l’errore quadratico medio (MSE) di validazione, con pari peso per le quattro suddivisioni. Il parametro α regola la penalizzazione dei coefficienti. KRR usa un kernel a base radiale (RBF). Il parametro γ determina quanto rapidamente la somiglianza diminuisce al crescere della distanza fra i vettori. Il test esterno resta escluso da queste scelte.

Il [riepilogo](results/summary.csv) distingue la correlazione calcolata su tutte le predizioni OOF dalla media e dalla deviazione standard delle correlazioni nei cinque fold. Nel primo caso le varianti sono ordinate tutte insieme. Nel secondo si formano cinque graduatorie separate. L’errore assoluto medio (MAE) e la radice dell’errore quadratico medio (RMSE) misurano lo scarto fra valori previsti e osservati. Valori più bassi sono migliori e la RMSE dà più peso agli errori grandi.

</details>

### Confronto fra tredici saggi

**Ogni colonna rappresenta un saggio.** Nelle due mappe di calore il blu indica accordo fra le graduatorie, il rosso un ordine tendenzialmente opposto e il bianco una correlazione vicina a zero. Il grassetto evidenzia il massimo fra le righe mostrate. Per ogni saggio calcoliamo la **differenza** fra le due correlazioni e il suo intervallo di confidenza (IC) al 95%. La penultima colonna riporta la mediana delle 13 differenze. L’ultima conta i saggi in cui anche l’estremo inferiore dell’intervallo è positivo.

| Che cosa cambia? | Che cosa resta fisso? | Saggi con ρ maggiore | Differenza mediana di ρ | IC 95% tutto sopra zero |
|---|---|---:|---:|---:|
| Dal solo sito a sito + delta | Ridge | 12 su 13 | +0,0248 | 6 su 13 |
| Da Ridge a KRR | Sito + delta | 13 su 13 | +0,0219 | 11 su 13 |

**1. Quanto conta la rappresentazione?** Nella prima figura il regressore è sempre Ridge. Tornando alla domanda iniziale, con la finestra ±20 al posto del sito, ρ scende da 0,713 a 0,611 su TEM-1. Su p53 Null Etoposide aumenta di 0,0403. Il calo su TEM-1, da solo, non dimostra che la struttura della proteina sia irrilevante.

Quando invece conserviamo il vettore del sito e aggiungiamo il delta, la correlazione cresce in 12 saggi. Nell’unico caso in cui scende, l’[intervallo della differenza](results/contrasts.csv) comprende zero.

![Spearman OOF di Ridge sulle sette rappresentazioni per ciascun saggio](results/ridge_all_assays.png)

**2. Quanto conta il regressore?** Nella seconda figura le prime tre righe mostrano i modelli zero-shot. Le altre due usano la stessa rappresentazione, sito + delta. **KRR supera Ridge in tutti i 13 saggi** con guadagni da +0,0060 a +0,0369.

La calmodulina mostra perché conviene leggere anche i valori di partenza. Qui si osserva il guadagno maggiore, da 0,134 a 0,171. Eppure ESM-C, senza aver visto le misure del saggio, arriva a 0,252.

![Spearman di ESM-2 150M e 650M, ESM-C 600M, Ridge e KRR sui saggi completi](results/methods_all_assays.png)

**Quanto è stabile il vantaggio?** Il *bootstrap appaiato* mostra quanto cambia la differenza quando alcune posizioni pesano di più e altre restano fuori. A ogni ripetizione entrambi i metodi sono valutati sulle stesse posizioni estratte con ripetizione. Le varianti dello stesso sito restano insieme e le predizioni rimangono fisse.

I percentili 2,5 e 97,5 delle 2.000 differenze (seed 0) delimitano l’IC al 95%. L’intervallo non misura la variabilità dell’addestramento o delle repliche di laboratorio. I confronti sono esplorativi, senza correzione per confronti multipli.

**Fin dove arriva il risultato?** I 13 saggi riguardano 8 proteine. p53 compare quattro volte, CYP2C9 e Spike due volte ciascuna. Non sono 13 repliche indipendenti. Il [notebook dei 13 saggi](notebooks/viral_benchmark.ipynb) raccoglie i confronti attuali. Il [notebook precedente](notebooks/human_phenotypes.ipynb) conserva le figure degli otto saggi iniziali e gli approfondimenti sulle proteine umane.

### CALM1 e CYP2C9

**CALM1.** Una variante che sostiene meglio la crescita del lievito potrebbe avere conseguenze diverse nell’uomo. Il risultato di ESM-C concorda con quello di [ProteinGym](https://github.com/OATML-Markslab/ProteinGym/blob/144fe22b07dfaeec2b366f2346203a9838a55b4c/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv). La [specificità del saggio](https://pmc.ncbi.nlm.nih.gov/articles/PMC6744288/) è una possibile spiegazione del basso accordo.

**CYP2C9.** Sulle [4.421 varianti comuni](src/bioscience_plm/cyp2c9.py) a 464 siti, attività e abbondanza hanno ρ = 0,749 **fra loro**. Se confrontiamo invece il modello con gli esperimenti, ESM-2 650M concorda maggiormente con l’attività (0,686) che con l’abbondanza (0,618). I due saggi condividono la [suddivisione per sito](data/processed/cyp2c9/position_folds.csv), ma cambiano anche i sistemi cellulari.

<details>
<summary>Perché CALM1 è difficile? Due controlli facoltativi sui dati pubblicati</summary>

**Che cosa significa superare 1?** Nello studio di Weile, 0 è la mediana delle varianti che interrompono prima del previsto la produzione della proteina. Il valore 1 è la mediana delle varianti *sinonime*, che lasciano invariata la sequenza di amminoacidi. **487 varianti su 1.813 (26,9%)** superano 1. Chiamiamo questo fenomeno *ipercomplementazione*. La soglia da sola non dimostra un vantaggio significativo di ciascuna variante rispetto al WT.

**Quanto conta la definizione del target?** Nella convenzione alternativa di Weile (*flipped*) ogni valore sopra 1 diventa il suo reciproco. Per esempio, 1,25 diventa 0,80. Con le stesse predizioni di ESM-C cambia la graduatoria sperimentale e Spearman passa da 0,252 a 0,362. **Il risultato ufficiale resta 0,252** sul target originale ProteinGym.

**Quanto è stabile la graduatoria dei siti?** Per ciascun sito con almeno due varianti estraiamo due sostituzioni distinte. Confrontiamo le due graduatorie dei siti ottenute dai soli punteggi sperimentali. La media di 2.000 correlazioni di Spearman (seed 0) è 0,093 su CALM1, 0,553 e 0,463 su CYP2C9 e 0,492–0,771 su p53.

Il nostro *same-site agreement* descrive la stabilità dei ranghi. [Vieira, Lin e Wilke (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060825/) studiano la variabilità tra siti ed entro sito con due statistiche diverse, RVSM e FHVS. La nostra correlazione non stima una quota di varianza. Il valore basso su CALM1 può riflettere effetti specifici delle sostituzioni o rumore sperimentale. Che la media locale attenui informazioni sulla sostituzione resta un’ipotesi.

Il [modulo facoltativo](src/bioscience_plm/calm1.py) riproduce entrambe le tabelle offline dalla radice con `python -m bioscience_plm.calm1`. Il [CSV ridotto](data/processed/calm1/weile_2017_scores.csv) deriva da [Weile et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5740498/), [Dataset EV1](https://pmc-oa-opendata.s3.amazonaws.com/PMC5740498.1/MSB-13-957-s003.zip) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Abbiamo allineato per `mut` la colonna `screen.score` di `CALM1_scores.csv` e `CALM1_flipped_scores.csv` alle 1.813 varianti ProteinGym, rinominando le colonne. I punteggi imputati o affinati sono esclusi.

</details>

<details>
<summary>Grafici originali di TEM-1 e p53 e dettagli sui regressori</summary>

![Spearman OOF delle sette rappresentazioni su TEM-1 e p53](results/ridge_comparison.png)

Su [TEM-1](results/supervised/krr_rbf/metrics.json) KRR raggiunge 0,7701 contro 0,7605 di Ridge su sito + delta. Con Ridge, la finestra ±20 rispetto al sito guadagna 0,0403 su Null Etoposide e perde 0,1016 su TEM-1 e 0,0304 su Kotler. Per Kotler l’intervallo comprende zero.

![Spearman OOF di Ridge e Kernel Ridge nelle 28 coppie saggio e rappresentazione di p53](results/tp53/krr_comparison.png)

Estendendo il confronto su p53 a tutte le sette rappresentazioni, KRR supera Ridge in [25 confronti su 28](results/tp53/comparisons.csv). In 19 l’intero intervallo è positivo. Qui ogni confronto riguarda una coppia saggio–rappresentazione. KRR con sito + delta + globale raggiunge il massimo fra i regressori su WT Nutlin (0,8327), Null Nutlin (0,6517) e Kotler (0,6755). Su Null Etoposide prevale di poco la finestra ±20 (0,6452 contro 0,6434).

Per gli altri saggi della tabella, KRR è stato valutato solo su sito + delta. L’ultima colonna misura l’effetto dell’aggiunta della media globale a Ridge. L’intervallo della differenza è positivo nei due saggi CYP2C9 e negativo su CALM1. Negli altri casi della tabella comprende zero.

| Saggio | KRR sito + delta | Ridge sito + delta | Ridge sito + delta + globale | Δρ aggiungendo la media [IC 95%] |
|---|---:|---:|---:|---:|
| CALM1 | 0,1709 | 0,1340 | 0,1139 | −0,0201 [−0,0364, −0,0058] |
| CYP2C9 attività | 0,7428 | 0,7246 | 0,7438 | +0,0192 [+0,0100, +0,0286] |
| CYP2C9 abbondanza | 0,6892 | 0,6671 | 0,6863 | +0,0192 [+0,0095, +0,0289] |
| SARS-CoV-2 Mpro | 0,4724 | 0,4557 | 0,4506 | −0,0051 [−0,0229, +0,0142] |
| Spike RBD binding | 0,4537 | 0,4226 | 0,4174 | −0,0052 [−0,0381, +0,0272] |
| Spike RBD expression | 0,3896 | 0,3604 | 0,3593 | −0,0011 [−0,0330, +0,0290] |
| Influenza A HA | 0,4899 | 0,4544 | 0,4598 | +0,0054 [−0,0043, +0,0151] |
| HIV-1 Rev | 0,4200 | 0,3886 | 0,3798 | −0,0088 [−0,0353, +0,0159] |

</details>

### Gruppo virale (SARS-CoV-2, Influenza A HA e HIV-1 Rev)

I cinque saggi coprono quattro proteine di tre virus. Le correlazioni zero-shot variano sia fra saggi sia tra modelli sullo stesso saggio. Per i cinque saggi, KRR su sito + delta ha uno Spearman OOF compreso tra 0,390 e 0,490. Queste differenze non bastano per attribuire un effetto all’origine virale o alla pressione selettiva.

<details>
<summary>Risultati già archiviati per singolo saggio</summary>

**SARS-CoV-2 Mpro.** Su `R1AB_SARS2_Flynn_2022` (306 aa, nessuna finestra) lo zero-shot resta molto basso (`0,0785` ESM-2 150M, `0,1048` ESM-2 650M, `0,0114` ESM-C 600M), mentre gli embedding congelati di ESM-2 150M portano Ridge a `0,4557` (`sito + delta`) e `0,4629` (`Finestra ±20`) e KRR `sito + delta` a `0,4724` (`+0,0167 [−0,0054, +0,0383]` contro Ridge).

**SARS-CoV-2 Spike RBD.** Su `binding` ed `expression` (finestra `1–1022` su `1.273 aa`, [fold condivisi](data/processed/sars2_spike/position_folds.csv) sui 201 siti `331–531`), lo zero-shot resta vicino a zero (`−0,0376` fino a `+0,0125`). Un controllo di sensibilità con ESM-2 650M sulla finestra C-terminale `252–1273` o sul solo dominio RBD `331–531` restituisce correlazioni analoghe (`−0,027` a `+0,019`): questa evidenza non punta sulla finestra `1–1022` come causa principale del segnale vicino a zero, senza escluderla in modo definitivo. Sulle [3.797 varianti comuni](src/bioscience_plm/spike.py), le due misure sperimentali nello stesso sistema *yeast surface display* correlano a `ρ = 0,738`. Con `sito + delta`, KRR raggiunge `0,4537` su `binding` (`+0,0311 [+0,0051, +0,0586]` vs Ridge) e `0,3896` su `expression` (`+0,0292 [+0,0013, +0,0583]` vs Ridge); su `expression` la finestra corta `±5` è la migliore configurazione Ridge (`0,3933`) e il fold 1 di `sito + delta` risulta molto più debole degli altri quattro (`0,0709` Ridge, `0,1011` KRR).

**Influenza A HA (`A0A2Z5U3Z0_9INFA_Doud_2016`).** Su 10.715 varianti (564 siti, 565 aa, nessuna finestra) emerge un forte divario nello zero-shot fra scale e famiglie: ESM-2 150M (`0,0636`) ed ESM-C 600M (`0,0570`) restano vicini a zero, mentre ESM-2 650M raggiunge `0,5067` (`ESM-C − 650M = −0,4497 [−0,5043, −0,3920]`). Con embedding congelati ESM-2 150M, Ridge sale da `0,3972` (`sito`) a `0,4544` (`sito + delta`) e `0,4598` (`sito + delta + globale`), e KRR `sito + delta` raggiunge `0,4899` (`+0,0355 [+0,0206, +0,0508]` vs Ridge).

**HIV-1 Rev (`REV_HV1H2_Fernandes_2016`).** Su 2.147 varianti (113 siti, 116 aa, `MSA_Neff_L = 104,8 High`), ESM-C 600M (`0,3926`) supera nettamente ESM-2 650M (`0,2404`, Δ `+0,1522 [+0,0771, +0,2216]`) ed ESM-2 150M (`0,1727`). Con Ridge è l’unico saggio del campione con inversione puntuale del delta: il solo sito (`0,4089`) supera `sito + delta` (`0,3886`), ma l’intervallo appaiato della differenza `sito + delta − sito` (`−0,0203 [−0,0525, +0,0132]`) comprende lo zero; la finestra `±20` cala invece in modo netto (`0,3127`, Δ `−0,0962 [−0,1672, −0,0318]`). Con KRR su `sito + delta`, Spearman sale a `0,4200` (`+0,0315 [+0,0118, +0,0532]` vs Ridge).

Il *same-site agreement* descrive quanto si conserva la graduatoria dei siti al cambiare delle sostituzioni considerate. Nei cinque saggi varia da 0,324 a 0,707. È calcolato sulle sole misure sperimentali e non spiega, da solo, le prestazioni dei modelli.

</details>

### Analisi regionale di p53

Sul saggio Null Etoposide, la media locale aiuta soprattutto fuori dal dominio di legame al DNA (DBD). Questo risultato mostra perché una singola correlazione sull’intera sequenza può nascondere differenze regionali.

<details>
<summary>Effetto della finestra dentro e fuori dal dominio di legame al DNA</summary>

Nei tre Giacomelli raggruppiamo le predizioni OOF secondo il sito modificato. Per ciascuna regione calcoliamo **Δρ = ρ(finestra ±20) − ρ(sito)**. La colonna *Fuori − dentro* confronta questi due guadagni. Se il valore è positivo, la finestra ha un vantaggio maggiore all’esterno.

Le due delimitazioni pubblicate, [95–292](https://www.nature.com/articles/s41392-025-02549-5) e [102–292](https://pmc.ncbi.nlm.nih.gov/articles/PMC3499055/), assegnano sette siti a gruppi diversi. La seconda analisi mostra quanto pesa questa scelta. Kotler copre solo 190 siti tra 102 e 292 (tutti tranne il 103). Non ci sono dati esterni al dominio per il confronto.

| Saggio | Δρ dentro 95–292 | Δρ fuori | Fuori − dentro [IC 95%] | Fuori − dentro con 102–292 [IC 95%] |
|---|---:|---:|---:|---:|
| WT Nutlin | +0,0046 | +0,0580 | +0,0534 [−0,0149, +0,1210] | +0,0476 [−0,0252, +0,1156] |
| Null Nutlin | +0,0085 | +0,0555 | +0,0469 [−0,0280, +0,1187] | +0,0496 [−0,0257, +0,1240] |
| Null Etoposide | −0,0119 | +0,1272 | **+0,1391 [+0,0446, +0,2248]** | **+0,1366 [+0,0495, +0,2281]** |

Ricampioniamo i siti separatamente nelle due regioni e calcoliamo il contrasto in ogni ripetizione. Solo in **Null Etoposide** l’intervallo del contrasto esclude lo zero con entrambi i confini. È un’analisi esplorativa su [predizioni esistenti](results/tp53/regions.csv). Le finestre possono attraversare il confine e la parte esterna include anche il dominio strutturato di tetramerizzazione. Il risultato da solo non dimostra un effetto del disordine.

</details>

### Saggi ancora da studiare

L’ubiquitina del lievito (`RL40A_YEAST`) e la diidrofolato reduttasi di *E. coli* (`DYR_ECOLI_Nguyen_2023`) sono estensioni previste. I 13 saggi presentati qui non le includono.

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
jupyter notebook notebooks/viral_benchmark.ipynb
```

Restano disponibili anche il [notebook umano](notebooks/human_phenotypes.ipynb) e i moduli diagnostici offline `python -m bioscience_plm.calm1` e `python -m bioscience_plm.spike`. Il [notebook p53](notebooks/tp53_exploration.ipynb) include il confronto regionale. I notebook TEM-1 conservano [esplorazione](notebooks/tem1_exploration.ipynb) e [confronto supervisionato](notebooks/tem1_supervised_exploration.ipynb). Il [notebook Colab p53](notebooks/colab_run_dms.ipynb) legge gli output per impostazione predefinita. Con `REPLAY = True` ripete la [replica ESM-2 e Ridge](results/tp53/provenance.json) in un’area temporanea. `RUN_ESMC` e `RUN_KRR` abilitano i due confronti aggiuntivi.

In modalità replica, il notebook Colab ricalcola KRR su CPU per ciascun saggio. Nel [run locale Giacomelli](results/tp53/supervised/wt_nutlin/krr_rbf/metrics.json) abbiamo condiviso le decomposizioni delle matrici tra i tre saggi, in FP64 su CPU e RTX 3090. Scelta dei parametri e stima finale restano separate per saggio. [Kotler](results/tp53/supervised/kotler_2018/krr_rbf/metrics.json) usa solo la CPU per KRR.

Per ESM-C usare un ambiente separato con i [vincoli SDK](requirements-esmc.txt). Il notebook cerca `.venv-esmc/bin/python` oppure il percorso specificato in `ESMC_PYTHON`.

```bash
uv --no-config venv --python 3.12 .venv-esmc
uv --no-config pip install --python .venv-esmc/bin/python --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1' 'torchvision==0.22.1'
uv --no-config pip install --python .venv-esmc/bin/python -e '.[esmc]' -c requirements-esmc.txt
.venv-esmc/bin/python -m unittest discover -s tests -p test_esmc.py -v
```
