# Do Earnings Call Transcripts Predict Post Earnings Volatility Beyond Company Identity?

## Summary
This project extends Yu, Liu & He (2025) by testing whether earnings-call transcripts predict the post-earnings volatility surprise: 3-day volatility beyond what a company's own history and the market quarter would predict. Starting from the paper's single embedding per call, I built progressively richer models: chunked embeddings of the full call with mean or attention pooling, a finance-specific encoder (FinBERT), and embeddings with each company's history removed.

No model beat predicting zero on the surprise, on the 2023 test set or across three walk-forward test years. The models do learn raw volatility, but several lines of evidence show that skill is company identity: calls cluster by company in embedding space (99.7% same-company nearest neighbors), swapping in a different company's call breaks the models, and removing company history eliminates the skill. A detectability test shows the limits of this null: at this sample size, a call-specific signal would need to explain roughly 10% of the variance to be found. The conclusion is no detectable signal at this scale, not proof of no signal.

## Problem and Motivation
My project is an extension of "Same Company, Same Signal: The Role of Identity in Earnings Call Transcripts" by Ding Yu, Zhuo Liu, Hangfeng He. Their research used text embedding models to predict future volatility of the company's stock. They concluded that transcript based models do not perform better than simply using the company's average past volatility. Additionally, they found that the transcript embeddings mainly encode which company is speaking. I wanted to expand on this framework and test whether there is additional signal from these calls that would indicate changes in volatility.

The question that this problem attempts to answer: Do earnings call transcripts predict post earnings volatility beyond the company's own history? I predict the volatility surprise: 3 day post call log volatility minus the company's own past average, minus the calendar quarter average.

I chose this project because I have prior work experience in Quantitative Finance at Bank of America where I was tasked with using text embedding models to categorize transactions. I wanted to combine my experience with NLP and the materials of this course to attempt to understand if models in the financial markets could be improved, such as the volatility text embedding model used in the paper.

## Data and Evaluation
This project uses DEC (Dense Earnings Call dataset), released by Yu et al. (2025). The data contains 1800 calls from 90 US companies (20 calls per company) across 11 sectors. The calls span from 2019-2023. The data from these calls includes three parts that join on a shared call ID:
- Transcripts (DEC.json): full call text, with a median of 9,400 words
- Embeddings (.npz): the paper's OpenAI embeddings (1,800 x 3072), plus two controls: random-ticker which only has the identity of the company and random-all which has neither identity nor content from the calls.
- Labels (DEC.csv): sector, call date, daily returns around each call, and volatility labels

### Data Cleaning
The following issues were resolved during the data cleaning process
- Fixed typos of sector names so that they were standardized
- 8 PepsiCo transcripts contained the call text more than once so I removed the extra call text
- Ensured there were no missing values, exactly 20 calls per company, no duplicate IDs, and no empty transcripts

### Label Verification
Recomputed the volatility labels from raw daily returns and matched the stored values. The label is the log of the standard deviation over a window ending on day k. So `lv3_future_1` mixes pre and post call days, and `lv3_future_3` is the true 3 day post call target


### Key Distributions and Patterns
- Event study: Volatility jumps about 1.7x once the window includes the first post call day
- The company's own past average reproduces the paper's baseline (MSE of 0.54). However, it only explains 9% of the variance. Most variation is quarter to quarter within a company, which raises the question of how much of the rest is predictable at all.
- Mean surprise volatility (the additional volatility compared to the company average) moves by quarter. It was positive in early 2020 and 2022, and negative in the 3rd quarter of 2021. This is why I am using a quarter adjustment.

### Evaluation
The target of this project is surprise3_q, defined as above, using 1710 calls (removing the first call from each company because that call has no history to subtract). The data is split into a training set of 2019-2021 (990 calls), a validation set of 2022 (360 calls), and a test set of 2023 (360 calls). All models are tuned on validation only; the test set is used only once.

A baseline model of predicting zero surprise volatility, meaning the volatility is the same as the company's past average, produces a test MSE of 0.5254. All other models are scored by their MSE gain over this baseline (positive = better).

A second baseline model is used as a positive control on raw 3 day log volatility. This model predicts the global mean volatility, producing a test MSE of 0.6333. This positive control is used to show if the models can learn anything from the text.

I used a company clustered paired bootstrap because calls from the same company aren't independent. It resamples the 90 companies rather than individual calls, keeping each company's calls together, and scores every model on the same draws, so comparisons between models are paired. All 95% confidence intervals in this report come from it.

Lastly, I use a walk-forward evaluation of three folds testing on 2021, 2022, and 2023, pooled to 1,080 test calls. This checks whether results hold across different market regimes.

## Models
I use three sets of models: baseline, chunked models, and identity removed models. 

### Baseline
The baseline model comes from the paper's single OpenAI embedding per call, fed to a small MLP. There are two limitations of this model which motivated exploration into other models. First, 94.7% of calls exceed the token limit. Second, a single vector averages a whole call into one point.

For reference, this baseline model will be referred to as model A throughout this project.

### Chunked Models
For the chunked models, I split each call into ~150 word chunks and embed every chunk. Next, I pool the chunks into one call vector, then a small MLP head. The models differ only in encoder and pooling. Two models use MiniLM, a general purpose encoder, 384-d, and the other two use FinBERT, a finance specific encoder, partly trained on earnings calls, 768-d. Additionally, two models use a masked mean pooling, and two models use attention with one learned query. All models have small heads, heavy dropout, and early stopping. The configurations were tuned on the validation set with 3 seeds and tested as 5 seed ensembles.

For reference, the models will be referred as follows throughout the project:
- Model B uses MiniLM and mean pooling
- Model C uses MiniLM and attention
- Model D uses FinBERT and mean pooling
- Model E uses Finbert and attention

### Identity Removed
The last model is identity removed. It uses the same chunked models, but each chunk minus the average of that company's previous calls (no look ahead). That way, the model sees only how this call differs from what the company usually says.

For reference, this model will be referred to as model F throughout the project. Applying the same identity removal with the other three encoder/pooling combinations gave the same result, except the MiniLM versions were significantly worse than predicting zero. Model F means FinBERT + attention.

## Results
![Main comparison of all models on the surprise and raw volatility](results/final_main_comparison.png)

Gain in test MSE over the baseline models (predict zero for surprise, predict global mean for raw). Positive means a better model. 95% company clustered bootstrap CIs.

### The volatility surprise
| Model | Representation | Surprise (2023 test) | Raw volatility (2023 test) |
|---|---|---|---|
| A | Paper's single OpenAI vector (Check-in 2) | −0.0011 [−0.0067, 0.0041] | +0.021 [−0.007, 0.049] |
| B | MiniLM chunks, mean pooling | −0.0006 [−0.0073, 0.0059] | +0.055 [0.029, 0.088] |
| C | MiniLM chunks, attention pooling | −0.0011 [−0.0061, 0.0038] | +0.057 [0.030, 0.089] |
| D | FinBERT chunks, mean pooling | −0.0021 [−0.0060, 0.0017] | +0.039 [0.001, 0.078] |
| E | FinBERT chunks, attention pooling | −0.0002 [−0.0046, 0.0041] | +0.065 [0.035, 0.097] |
| F | FinBERT, company history removed (attention) | −0.0025 [−0.0084, 0.0035] | +0.010 [−0.023, 0.042] |

For volatility surprise, no model's confidence interval is completely above zero, meaning no model beats predicting zero. The largest upper bound is +.0059 which is roughly 1.1% of the predict zero MSE. This means that any benefit from the text is at most about 1%.

In addition, swapping MiniLM for FinBERT (model D - model B) made no significant difference, with a confidence interval of [-.0062, +.0034]. Switching mean pooling and attention also made no significant difference (C − B [−.0035, +.0029]; E − D +.0019 [−.0028, +.0071]).

### Raw volatility (positive control)
The chunked models are significantly better than the global mean baseline model while model A isn't significantly stronger. Model E (FinBERT + attention) is the best, closing about 70% of the gap between global mean and the company baseline. This indicates that the pipeline can indeed catch signal. The next section will explore what the model actually learns. Additionally, the identity removed models are not significantly better than the baseline.

### Walk-forward Evaluation
The walk forward evaluation is pooled over 1,080 test calls across 2021-2023. No model beats predicting zero surprise. Additionally, no model is positive in more than one year. 2022 is the worst for the chunked models.

For raw volatility, all four chunked models stay significant across years, with E being the best. However, each model reuses the configuration tuned on 2022 validation data, which is fold 2's test year, causing a look ahead bias in the hyperparameter choice. I will speak on this more in limitation.

## What the Models Actually Learn (Failure Analysis)

### The embeddings encode company identity
![Calls from the Same Company Cluster](results/final_tsne_identity.png)

After averaging each call's chunk vectors, its most similar other call is from the same company 99.7% of the time for MiniLM and 95.9% of the time for FinBERT. Before any model is trained, the embeddings are basically a company fingerprint. This reproduces the paper's finding with two new encoders.

### Shuffle Test
![Swapping in another quarter from the same company changes nothing; swapping in a different company's call breaks the model](results/ci3_shuffle_test.png)

To see what the models actually learned, I used a shuffle test. Models B and C were trained normally on raw volatility. At test time, each call's chunks were replaced with either another 2023 call from the same company, or a random call from a different company. If it only recognizes the company, then the same company replacement would change nothing and the different company replacement would break it. If the model used this call's content, swapping in another quarter would hurt it.

As the figure shows, the difference between the true call and the same-company swap is not significant (B [−0.0074, 0.0063]; C [−0.0071, 0.0066]), while the different-company swap is significantly worse (B [0.042, 0.113]; C [0.040, 0.109]).

This indicates that the models don't need this specific call because any call from the same company works equally well. On the other hand, a different company's call makes it worse than the global mean because the model predicts the wrong company's typical volatility. This means that most of the raw volatility signal is company identity. The surprise subtracts each company's own history, which removes that, so nothing is left to learn. This is consistent with the paper's "same company, same signal" finding.

### Removing identity removes the skill
Model F subtracts each company's prior call average. The same company nearest neighbors drop from 95.9% to 27.4% for FinBERT and 99.7% to 65.6% for MiniLM (look at the right panel of the cluster visualization). After doing this, the signal in raw volatility drops, with the model no longer significantly outperforming the global mean. There is no call specific signal for the surprise volatility either, meaning that identity was most of the skill.

### Where attention looks
To understand why attention didn't outperform mean pooling, I looked at which chunks attention gave the most weight to and how much weight they gave. Model C (MiniLM + attention) is nearly uniform, giving only small weight differences. This means it behaved like mean pooling. 

Model E (FinBERT + attention), trained on the surprise volatility, gives more concentrated weights with the top chunk getting ~20% of the weight. However, in 99% of test calls, the highest weighted chunk is the operator's welcome line. One example of the operator's line is "Welcome to Abbott's Second Quarter 2023 Earnings Conference Call". The only information that line contains is the company name and quarter which is what the surprise target removes. Even when attention concentrates, it focuses mostly on identity. This comes from a single trained model, so it shows what attention can focus on rather than a result averaged across seeds.

### What the null can and can't rule out
To check if the models could have found a signal if one existed, I used a detectability test. I hid a fake, call specific signal of known size in the surprise labels. The company component was removed so it can't be learned through identity. Then, I retrained, and checked whether the model recovered it. Planted signal sizes ranged from 0% to 10% of the label variance.

![Models Struggled to Catch Planted Signal](results/final_detectability.png)

Model B detects nothing, even when there is a large planted signal of 10% it only recovers about 4% of the improvement that perfect knowledge of the planted signal would give. 

This leads me to the conclusion there is no detectable call specific signal at this scale. This does not mean that there is no signal. Company identity drowns out the call to call variation, and 990 training calls is too few for high dimensional features.

## Limitations and Future Work
There were a few limitations during this project that are important to address.
- Small Sample: Only 90 companies. I used walk forward to try to add calls, but it barely narrows the confidence intervals because the bootstrap resamples companies. The study can only detect fairly large effects
- Configuration reuse across all folds: The walk forward reused the configs tuned on 2022 validation data, which is fold 2's test year, creating look ahead bias
- Model F's distribution shift: training calls have fewer prior calls to average (1-11) than test calls (12-19), so the deviation features are noisier in training. This could explain why the MiniLM F models were significantly worse than zero
- Frozen encoders: no encoder was fine tuned on the volatility task
- Corrected Claims from check-in-2.md: under the company clustered boostrap, the check in 2 random ticker result becomes borderline, weaker than originally reported

There is also future work which could be explored:
- Adding more companies to the data
- Fine tuning an encoder on the task rather than using frozen embeddings
- Targets where call content could matter more, such as analyst forecast changes

## Reproducibility
Full instructions are in the [README](README.md): environment (`requirements.txt`, Python 3.13), how to obtain the data ([DATA.md](DATA.md)), and the order to run the notebooks, with what each one produces.

- Quick demo (no data needed): [05_final_figures.ipynb](notebooks/05_final_figures.ipynb) rebuilds the main results tables and figures from the saved predictions in `results/`.
- Full pipeline: notebooks 01–04 rebuild everything from the raw data. The FinBERT embedding and tone-scoring steps take about 50 minutes each on first run and are cached afterwards.
- Determinism: all models use fixed seeds (5-seed ensembles; bootstrap seed 0). A clean rerun of notebook 04 reproduced every reported number exactly.

## References

Yu, D., Liu, Z., & He, H. (2025). Same Company, Same Signal: The Role of Identity in Earnings Call Transcripts. *Findings of the Association for Computational Linguistics: ACL 2025.* https://aclanthology.org/2025.findings-acl.946/

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019.* https://arxiv.org/abs/1908.10084

Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. *Advances in Neural Information Processing Systems 33.* https://arxiv.org/abs/2002.10957

Huang, A. H., Wang, H., & Yang, Y. (2023). FinBERT: A Large Language Model for Extracting Information from Financial Text. *Contemporary Accounting Research, 40*(2), 806–841. Model: `yiyanghkust/finbert-tone` (Hugging Face).

van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605.

Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems 32.*

Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Speer, R. ftfy: fixes text for you. https://github.com/rspeer/python-ftfy

OpenAI. tiktoken. https://github.com/openai/tiktoken

## AI Use
Claude was used in the following ways

Research:
- Checking if any papers had been written expanding on the original paper
- Researching a general encoder (MiniLM) and finance specific encoder (FinBERT), token counting (tiktoken), and ways to clean the encoding errors (ftfy)
- Researching what a detectability test is and how to implement it
- Researching the reason for a shuffle test

Code:
- Debugging code
- Ensuring pytorch wasn't silently breaking in any of my code
- Adding comments to code for readability
- Implementing the detectability test
- Implement the company clustered paired bootstrap


Writing:
- Formatting tables in final report and check ins
- Checking grammar and spelling
- Shortening sentences which were too long or were difficult to read
- Confirming that all of the numbers I wrote in the report accurately reflected my results
