### Portfolio Under the Microscope: t-Student vs. Gaussian VaR ###
# Why Nobel Prize Math Sometimes Fails in the Real World

1. What’s the Goal Here? (Executive Summary)
I’ve analyzed 24 years of portfolio data (2000–2024) to see how different mathematical models handle the "worst-case scenario" or Value at Risk (VaR). I compared three distinct approaches:
    Historical: Simple "look-back" logic based on what actually happened.
    Gaussian: The classic "Bell Curve" theory.
    t-Student: A flexible approach that adapts to how much the market is actually panicking.
The Verdict: If you rely on the Gaussian (Normal) distribution for a 99% confidence level, you’re asking for trouble. The t-Student model wins because it doesn't pretend "Black Swans" don't exist; it actually predicts the moments when the market bleeds.

2. The Portfolio Mix & The Hard Truth
The portfolio consists of 8 equally-weighted assets:
    US Tech: Apple, Microsoft, Google, Amazon, Meta.
    FX: USDCAD, AUDUSD.
    Commodities: Brent Oil.

Diagnostics: Is the market "Normal"?
Short answer: Absolutely not.
    Kurtosis (5.64): In a "normal" world, this should be 3.0. A result over 5 means we have "Fat Tails"—extreme crashes happen way more often than textbooks predict.
    Skewness (-0.68): There’s a clear lean to the left. Translation: When it rains, it pours; losses are typically much more violent than sudden gains.
    Jarque-Bera Test: With a p-value of 0.0000, we can officially throw the "Normal Distribution" assumption in the trash.

3. Where the Gaussian Theory Fails
At a 95% confidence level (your average "bad day"), most models perform similarly. The danger starts at the 99% level (the crisis scenario):

Method      VaR 99%     What does this actually mean?
Historical  3.65%       This is what we actually lost during real-world extremes.
Gaussian    2.73%       Underestimated risk by nearly 1%!

My Take: On a $100M portfolio, the Gaussian model tells you everything is fine, while you’re actually risking an extra million dollars that the model "forgot" to account for. That’s exactly the kind of gap that wiped out banks in 2008.

4. Why t-Student Saves the Day
Instead of a rigid bell curve, the t-Student model uses a parameter called v (degrees of freedom). Think of it as a "realism slider":
    When markets are calm, it acts like a standard Gaussian model.
    When things get ugly (COVID, financial crises), it automatically "thickens the tails" to account for extreme risks.

In my backtesting, the t-Student was the most "honest" model. Even if it’s slightly conservative at times, in risk management, I’d much rather be pleasantly surprised than go bust because of an optimistic model.

5. The Strategy: How to Use This
I built a simple risk-management mechanism: if my t-Student VaR 99% forecast crosses the 3% threshold, we cut our exposure by 50% and move to cash.
The Result?
    We dodge the worst drawdowns.
    The portfolio is significantly less volatile.
    We pay a small "insurance premium" in terms of annual returns (roughly 0.3-0.5% drag), but we sleep much better knowing the downside is capped.

6. Conclusions & Next Steps
    Gaussian is for optimists; t-Student is for realists. For regulatory reporting and sizing large positions, t-Student is the clear choice.
    Next Up: GARCH: I plan to integrate GARCH to better capture "Volatility Clustering"—the fact that if the market was wild yesterday, it’s probably going to be wild today.