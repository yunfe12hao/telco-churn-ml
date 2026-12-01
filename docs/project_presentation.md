# Project Presentation — 3-Minute Interview Script

A spoken script for a Data Analyst / Data Scientist internship interview, plus the
questions this project invites. All numbers are the ones recorded in
`outputs/tables/` after the recorded rerun. Practice out loud — reading the script is
not the same as being able to deliver it.

---

## 1. English script (~3 minutes)

### 0:00–0:30 — Business problem
"The retention team at a telecom company can only call a small slice of the customer base
each month, but about one in four customers churns. So the question is not 'who might
churn' in general — it is 'who do we call first, when we can only call a few hundred
people'. I built a risk-ranking system for that prioritisation problem, and I was careful
to keep two things apart: identifying likely churners, and actually changing their
behaviour."

### 0:30–1:00 — Data and methodology
"The data is the IBM Telco Customer Churn set: 7,043 customers, 21 columns, 26.5% churn.
Eleven total-charge values were blank and every one of them belonged to a customer with
zero tenure, so I converted the column to numeric and filled those with zero. I kept
customer ID out of the features and used a stratified 80/20 split with a fixed seed, which
gives 5,634 training and 1,409 test customers. All scaling and one-hot encoding sits inside
a scikit-learn Pipeline, so it is fitted per fold and never sees validation data. I compared
Logistic Regression, a pruned Decision Tree and a Random Forest with the same five-fold
stratified CV."

### 1:00–1:45 — Model comparison
"On cross-validation the logistic regression scores 0.846 ROC-AUC, the random forest 0.848,
the decision tree 0.833; on the hold-out set it is 0.842, 0.844 and 0.835. So the gap between
the top two is about two thousandths — much smaller than the fold-to-fold variation, which
is around one hundredth. That is why I did not simply pick the highest AUC. I made logistic
regression the champion and random forest the challenger: the forest's advantage on short
contact lists is unstable — better at two hundred, worse at fifty and a thousand, exactly
tied at five hundred — while logistic regression is simpler to explain to a retention team
and much cheaper to maintain. I describe that as a maintainability judgement, not a
statistically proven improvement, because I did not run a significance test or measure
latency."

### 1:45–2:30 — Business impact
"For the business view I used out-of-fold predictions on the training cohort, ranked by
predicted probability, and computed precision, recall and lift at several contact capacities.
With a hundred calls, the list contains 89 of the 1,495 real churners — precision 0.89, lift
3.35. With five hundred calls, which was my illustrative monthly capacity, it contains 381
churners, precision 0.76, lift 2.87. Pushing to two thousand calls still catches 74% of all
churners. Then I loaded the scores into SQLite and joined them with customer attributes: 42.7%
of month-to-month customers churned versus 2.9% on two-year contracts, and the single segment
of month-to-month customers in their first twelve months holds 1,594 customers, churns at
51%, and accounts for 54% of all churners — it also absorbs 410 of the 500 contact slots.
Again, that is identification: lift tells you how many churners are in the list, not how many
you would save."

### 2:30–3:00 — Limitations and next steps
"The honest limits: this is a static historical model, not a deployed forecast; there is no
out-of-time validation. The out-of-fold scores still carry some selection optimism, because
the random forest hyperparameters were tuned on the same CV — I did not run nested CV. And
high risk is not the same as high benefit: without a randomised contact experiment and cost
data, I cannot claim any retention uplift or ROI. The next step I would propose is exactly
that experiment — a control group and a treatment group at two contact capacities — plus
calibration checks and out-of-time validation."

---

## 2. 中文讲稿（约 3 分钟）

### 0:00–0:30 业务问题
"电信公司的挽留团队每个月只能联系很小一部分客户，但大约每四个客户就有一个流失。所以问题
不是『谁会流失』，而是『只能打几百个电话时，先打给谁』。我做的就是为这个优先级问题搭建
风险排序，并且刻意区分两件事：识别出可能流失的人，和真正改变他们的行为。"

### 0:30–1:00 数据与方法
"数据是 IBM 的 Telco Customer Churn：7,043 名客户、21 列，流失率 26.5%。TotalCharges 有
11 个空值，全部属于在网时长为 0 的客户，所以我把这一列转成数值后填 0。客户 ID 不进特征，
用固定种子的分层 80/20 划分，得到 5,634 条训练、1,409 条测试。所有标准化和独热编码都放在
scikit-learn 的 Pipeline 里，按折拟合，不会碰到验证数据。我用同一套分层五折比较了逻辑回归、
剪枝后的决策树和随机森林。"

### 1:00–1:45 模型比较
"五折交叉验证上，逻辑回归 0.846 ROC-AUC，随机森林 0.848，决策树 0.833；测试集上是
0.842、0.844、0.835。前两名的差距只有两个千分点，远小于折间波动（约一个百分点的量级）。
所以我没有直接选 AUC 最高的模型，而是把逻辑回归定为 Champion、随机森林定为 Challenger：
随机森林在短名单上的优势不稳定——200 人时更好，50 和 1000 时更差，500 人时完全打平——而
逻辑回归更容易向业务解释、维护成本更低。我把它表述为可维护性判断，而不是统计上显著的提升，
因为我没有做显著性检验，也没有测延迟。"

### 1:45–2:30 业务价值
"业务侧我用训练集上的折外预测，按预测概率排序，计算不同联系容量下的 precision、recall 和
lift。只打 100 个电话时，名单里包含 1,495 名真实流失客户中的 89 名——precision 0.89，
lift 3.35。打 500 个电话（我设定的示例月度容量）时包含 381 名，precision 0.76，lift 2.87。
放宽到 2,000 个电话仍能覆盖 74% 的流失客户。之后我把分数写入 SQLite，和客户属性 join：月度
合同客户流失率 42.7%，两年合同只有 2.9%；而『月度合同 × 入网 12 个月内』这一个分群有 1,594
人、流失率 51%，占全部流失客户的 54%，还吃掉了 500 个名额中的 410 个。同样要强调，这是识别
能力：lift 说的是名单里有多少流失客户，不是能留住多少人。"

### 2:30–3:00 局限与下一步
"诚实的局限：这是静态历史模型，不是已部署的预测；没有做时间外验证。折外分数仍有选择偏差，
因为随机森林的超参数是在同一套 CV 上选的，我没有做嵌套 CV。另外高风险不等于高收益：没有
随机对照的联系实验和成本数据，我不能声称任何挽留提升或 ROI。下一步我会先做这个实验——设
对照组，并在两个联系容量下比较——再加上校准检查和更晚队列的时间外验证。"

---

## 3. Interview Q&A

**Q1. Why put everything in a Pipeline — what exactly does it prevent?**
Scaling and one-hot encoding learn parameters from data. If I fit them on the full dataset
before splitting, the training rows already carry information from the validation/test rows
(mean, standard deviation, category list), and cross-validation scores become optimistic.
Inside a `Pipeline`, `fit` happens on the fold's training part only, so each validation fold
is genuinely unseen. It also guarantees the exact same transform is applied at prediction
time.

**Q2. What is the difference between CV, OOF and OOB?**
CV scores summarise the model's performance: five validation scores, one per fold.
OOF predictions are the per-customer predictions made by the fold model that did **not**
train on that customer — the same five folds, but kept as one column of 5,634 scores, which
is what the ranking uses. OOB is random-forest specific: each tree sees a bootstrap sample,
and roughly a third of rows are left out of that tree; `oob_decision_function_` aggregates
those left-out predictions. OOB and OOF both avoid self-prediction, but OOB comes from a
single fit on all training data, so it is not a substitute for CV when selecting
hyperparameters.

**Q3. ROC-AUC, Average Precision, a fixed threshold and Top-K — how do they differ?**
ROC-AUC and AP measure ranking quality over all thresholds (AP focuses on the positive class
and is more sensitive when the positive rate is low). A fixed threshold produces one
confusion matrix, so Precision/Recall depend on where you cut. Top-K fixes the number of
contacts instead of the probability, which is what an operations team actually controls:
"we can call 500 people". That is why the business table uses K, and why all of these
numbers can disagree — the decision tree has the best precision at 0.5 but the weakest
ranking.

**Q4. Why logistic regression as champion when random forest has a slightly higher AUC?**
Because the difference (0.0017 CV) is smaller than fold noise, and because the decision
criterion is operational: the RF's Top-K advantage flips sign across K (better at 200 and
1,500; worse at 50, 100, 1,000, 2,000; tied at 500), while LR is simpler, monotone in the
log-odds, and easy to explain. I present it as a maintainability/robustness judgement, not a
significance claim.

**Q5. Does permutation importance prove that `Contract` causes churn?**
No. Permutation importance measures how much ROC-AUC drops when a feature's values are
shuffled on validation data — a predictive-contribution measure. It is affected by correlated
features (they can share or mask importance), and it says nothing about intervention: if I
changed a customer's contract, the model would not necessarily follow. Causal claims need
experiments, not feature importance. It is also computed on the raw columns, so it is not
directly comparable with LR coefficients.

**Q6. High risk equals high benefit — true or false?**
False. Risk ranking finds customers likely to churn; benefit depends on how much an
intervention changes their behaviour and what it costs. A customer with 90% churn risk may be
unreachable or already decided, while a 30%-risk customer might respond strongly. Without a
randomised experiment, cost per contact and margin/CLV data, this project can only measure
identification.

**Q7. How does the SQL part work?**
Notebook 04 writes the 5,634 training customers and their OOF scores into a local SQLite
database: `customers` and `risk_predictions`, joined one-to-one on `customerID`. Three
queries then do the segmentation: churn rate by contract; a tenure-band allocation query with
`SUM(...) OVER ()` for the share of the 500-slot budget; and a joint contract × tenure query
with `HAVING COUNT(*) >= 50` and a global `DENSE_RANK` on the unrounded churn rate. I check
the SQL aggregates against an independent pandas aggregation, so a mismatch would show up
immediately.

**Q8. How would I reproduce this, and what are the known gaps?**
Clone, put the CSV in `data/`, create a Python 3.12 environment, install
`requirements-lock.txt` plus `pip install -e .`, then run the four notebooks in order (each
with a fresh kernel, working directory `notebooks/`) and `pytest`. Known gaps: the test set
was inspected during earlier teaching iterations, hyperparameters were tuned on the same CV
as the OOF comparison (no nested CV), no out-of-time validation, no calibration study, no
cost or latency measurement, and the raw data's license is unverified — which is why the CSV
is not committed.

---

## 4. Delivery checklist for the candidate

- Rehearse the 30-second problem framing until it is fluent without notes.
- Be able to say the four headline numbers from memory: 0.846 CV AUC, 89 at K=100, 381 at
  K=500, 54% of churners in the month-to-month × 0–12-month segment.
- Always say "identification" when quoting lift; never claim it as retention uplift.
- Have one concrete answer ready for "why not just deploy the random forest".
