# China (CHN) & Quantitative Research Literature Corpus (100 Sources)

> **Provenance & Honesty Note:** This file indexes the 100 references (60 China-specific papers, 25 general quantitative papers, 15 books) supplied for the workspace research system, mapping each domain's documented focus to concrete BRAIN `FastExpr` and research-auditor rules. Paywalled full texts have **not** been ingested verbatim; entries below summarize titles, focus areas, and established principles rather than claiming unread empirical coefficients.

## Part I — 60 China-Specific Research Papers

### A. Asset Pricing, Factor Models & Market Anomalies (1–12)
1. *Anomalies in the China A-Share Market* — 32 different anomalies
2. *Size and Value in China* — China-specific size and value factors
3. *Factor Models for Chinese A-Shares* — factor model evaluation
4. *Finding Anomalies in China* — **highest-priority hypothesis index**: 454 univariate trading/accounting strategies
5. *Taming the Factor Zoo: New Evidence from China* — factor selection and redundancy
6. *Anomalies in Chinese A-Shares* — differences between US and Chinese factors
7. *More Powerful Tests for Anomalies in the China A-Share Market* — statistical testing
8. *Evaluating Asset Pricing Models: A Revised Factor Model for China* — local asset-pricing benchmarks
9. *The Cross Section of Expected Stock Returns in the Chinese A-Share Market* — firm characteristics
10. *A Behavioral Factor Model for China A-Share Market* — behavioural biases
11. *Fundamental Anomalies and the Size Puzzle in China* — financial statement information
12. *The Real Value of China's Stock Market* — price informativeness

**System Rule (Section A):** Benchmark every `CHN` signal against local A-share factor families (size/EP/profitability/turnover/reversal), not US Fama-French priors. Treat distinct datasets as potentially redundant until incremental predictive power (`ProdCorr < 0.60`, residual $\epsilon$) is verified.

### B. Momentum, Reversal, Price & Volume (13–25)
13. *Only Strong Short-Term Contrarian Effect Exists in Chinese Stock Market* — reversal and `T+1`
14. *Does Short-Term Momentum Exist in China?* — momentum replication
15. *Intraday Momentum and Reversal in Chinese Stock Market* — intraday predictability
16. *The Evolvement of Momentum Effects in China* — changing market regimes
17. *Momentum or Contrarian Trading Strategy: Which One Works Better in the Chinese Stock Market?* — momentum vs reversal
18. *The Asymmetric Momentum Effect in the Chinese Class A Share Market Amid Market Swings* — market state dependence
19. *Price Overreaction to Up-Limit Events and Revised Momentum Strategies in the Chinese Stock Market* — price limits and overreaction
20. *Volume and Stock Returns in the Chinese Market* — volume and expected returns
21. *Trading Volume, Anomaly Returns and Noise Trader Risk in China* — noise trading and turnover
22. *The Overnight Return Puzzle and the T+1 Trading Rule in Chinese Stock Markets* — overnight returns
23. *The Volatility Effect in China* — volatility anomalies
24. *Liquidity and Asset Pricing: Evidence from the Chinese Stock Markets* — liquidity and risk
25. *Order Imbalances and Market Efficiency: New Evidence from the Chinese Stock Market* — order flow and efficiency

**System Rule (Section B):** Account for both supporting and contradictory findings across horizons/periods. Separate overnight vs intraday returns, model `T+1` constraints explicitly, and condition momentum/reversal on volatility or market state rather than fitting static daily reversal pools (heavily crowded in `CHN`).

### C. Behavioural Finance & Investor Attention (26–37)
26. *Retail Trading and Return Predictability in China* — different investor groups
27. *The Trading Behavior of Institutions and Individuals in Chinese Equity Markets* — institutional vs retail
28. *Investor Attention and Anomalies: Evidence from the Chinese Stock Market* — attention-related effects
29. *Investor Attention Factors and Stock Returns: Evidence from China* — attention factors
30. *Does Investor Attention Affect Stock Trading and Returns? Evidence from Publicly Listed Firms in China* — search-volume information
31. *A New Attention Proxy and Order Imbalance: Evidence from China* — online investor attention
32. *Is Attention-Based Stock Buying Profitable? Empirical Evidence from Chinese Individual Investors* — attention-based behaviour
33. *Stock Market Entry Timing and Retail Investors' Disposition Effect* — behavioural biases
34. *Trading Performance, Disposition Effect, Overconfidence, Representativeness Bias, and Experience of Emerging Market Investors* — investor psychology
35. *Institutional Trading in Volatile Markets: Evidence from Chinese Stock Markets* — institutional impact
36. *Market Ambiguity, Investor Sentiment and Market Anomalies* — sentiment and uncertainty
37. *Determinants of Stock Attention and Behavioral Preferences* — retail attention

**System Rule (Section C):** Distinguish retail attention spikes (often transient overreaction) from persistent institutional accumulation. Classify Baidu search, news popularity, and retail sentiment under `ATTENTION_SEARCH` / `EVENT_SENTIMENT` and test sign dependence carefully.

### D. Chinese Market Microstructure (38–49)
38. *Microstructure of the Chinese Stock Market: A Historical Review* — comprehensive overview
39. *Cranes Among Chickens: The General-Attention-Grabbing Effect of Daily Price Limits in China's Stock Market* — price limits & attention
40. *Price Limit Performance: New Evidence from a Quasi-Natural Experiment in China's ChiNext Market* — regulatory changes
41. *Price Limit Change and Magnet Effect: The Role of Investor Attention* — price-limit dynamics
42. *Magnet Effect of Price Limits in China's Stock Markets Based on Counterfactual Simulation* — statistical modelling
43. *Post-Hit Dynamics of Price Limit Hits in the Chinese Stock Markets* — price behaviour
44. *Reconsidering Price Limit Effectiveness* — alternative empirical evidence
45. *The Cooling-Off Effect of Price Limits in the Chinese Stock Markets* — market stability
46. *The Chinese Trading Halt Puzzle* — trading suspensions
47. *The Impacts of Circuit Breakers on China's Stock Market* — market-wide restrictions
48. *Short-Selling, Margin-Trading, and Price Efficiency: Evidence from the Chinese Market* — market efficiency
49. *Short-Sale Constraints and Cross-Predictability: Evidence from Chinese Market* — information diffusion

**System Rule (Section D):** Account for `T+1`, daily price limits (magnet & cooling-off dynamics), trading halts, circuit breakers, and asymmetric short-sale/borrow constraints when interpreting simulation asymmetry (`S(X) + S(-X) != 0`), turnover drag, and cross-stock lead-lag effects.

### E. Fundamentals, Earnings & Information (50–60)
50. *Post-Earnings Announcement Abnormal Return in the Chinese Equity Market* — earnings surprises
51. *Stock Price Reactions to Earnings Announcements: Evidence from Chinese Markets* — information incorporation
52. *Is Post Earnings Announcement Drift a Priced Risk Factor in Emerging Markets? Chinese Evidence* — earnings-related risk
53. *Stock Market Reactions to Financial Statement Announcement: An Empirical Investigation Based on Chinese A-Shares* — financial disclosures
54. *Price Discovery Around Earnings Announcements: Evidence from China* — information timing
55. *Idiosyncratic Return Variation: Firm-Specific Information or Noise?* — stock return synchronicity
56. *The Leaders' Shadow: Excessive Information Spillover in the Chinese Stock Market* — inter-company relationships
57. *Post Earnings Announcement Drift: A Simple Earnings Surprise Measure, the Medium Effect of Investor Attention and Investing Strategy* — earnings & attention
58. *Competing Information and Attention Allocation: Evidence from China* — information overload
59. *Short-Sale Refinancing and Price Adjustment Speed to Bad News* — negative information
60. *Individual Investors' Propensity to Speculate and A-Share Premiums in China's A-Shares and H-Shares* — market segmentation

**System Rule (Section E):** Focus on announcement timing, slow bad-news incorporation under short-sale limits, competing-information overload, and supply-chain/leader spillover mechanisms rather than static accounting ratios alone.

---

## Part II — 25 General Quantitative Research Papers

### F. Alpha Discovery & Mathematical Finance (61–68)
61. *101 Formulaic Alphas* — Kakushadze
62. *The Cross-Section of Expected Stock Returns* — Fama & French
63. *Common Risk Factors in the Returns on Stocks and Bonds* — Fama & French
64. *A Five-Factor Asset Pricing Model* — Fama & French
65. *Digesting Anomalies: An Investment Approach* — Hou, Xue & Zhang (`q`-factor model)
66. *Replicating Anomalies* — Hou, Xue & Zhang
67. *Open Source Cross-Sectional Asset Pricing* — Chen & Zimmermann
68. *Empirical Asset Pricing via Machine Learning* — Gu, Kelly & Xiu

### G. Statistical Validation & Overfitting (69–74)
69. *... and the Cross-Section of Expected Returns* — Harvey, Liu & Zhu (multiple testing)
70. *Does Academic Research Destroy Stock Return Predictability?* — McLean & Pontiff (alpha decay)
71. *The Probability of Backtest Overfitting* — Bailey, Borwein, López de Prado & Zhu
72. *The Deflated Sharpe Ratio* — Bailey & López de Prado
73. *The Statistics of Sharpe Ratios* — Andrew Lo
74. *Data-Snooping, Technical Trading Rule Performance, and the Bootstrap* — White

### H. Fundamental Quantitative Anomalies (75–85)
75. *Does the Stock Market Overreact?* — De Bondt & Thaler
76. *Returns to Buying Winners and Selling Losers* — Jegadeesh & Titman
77. *Fads, Martingales, and Market Efficiency* — Lehmann / Poterba & Summers family
78. *Short-Term Momentum* — Medhat & Schmeling
79. *Price Momentum and Trading Volume* — Lee & Swaminathan
80. *Illiquidity and Stock Returns* — Amihud
81. *Liquidity Risk and Expected Stock Returns* — Pástor & Stambaugh
82. *The Cross-Section of Volatility and Expected Returns* — Ang, Hodrick, Xing & Zhang
83. *The Other Side of Value: The Gross Profitability Premium* — Novy-Marx
84. *Quality Minus Junk* — Asness, Frazzini & Pedersen
85. *Shrinking the Cross-Section* — Kozak, Nagel & Santosh

---

## Part III — 15 Essential Books (86–100)
86. *The Handbook of China's Financial System* — Amstad, Sun & Xiong
87. *China's Financial Markets* — Neftci & Ménager-Xu
88. *Finding Alphas* — Igor Tulchinsky
89. *Active Portfolio Management* — Grinold & Kahn
90. *Advances in Financial Machine Learning* — Marcos López de Prado
91. *Machine Learning for Asset Managers* — Marcos López de Prado
92. *Analysis of Financial Time Series* — Ruey S. Tsay
93. *Trading and Exchanges* — Larry Harris
94. *Market Microstructure Theory* — Maureen O'Hara
95. *Asset Pricing* — John Cochrane
96. *The Econometrics of Financial Markets* — Campbell, Lo & MacKinlay
97. *An Introduction to Statistical Learning (Python Edition)* — James, Witten, Hastie & Tibshirani
98. *The Elements of Statistical Learning* — Hastie, Tibshirani & Friedman
99. *Financial Modeling* — Benninga & Mofkadi
100. *Quantitative Equity Portfolio Management* — Chincarini & Kim
