# Making a computer bracket

Innumerable approaches have been made to create the optimal computer selected bracket for march madness. This is yet another unasked for addition to that innumerable list.

The goal of this approach is not to predict which teams were most likely to get upset, or what outcomes were most likely, but to play the game and pick a bracket most likely to win vs human picked brackets. There are three main parts: 1. simulating realistic march madness outcomes 2. creating a model of human brackets 3. finding the bracket that gives you the best chance to win the simulated events vs simulated human brackets.

# Simulating march madness outcomes

Lots of dedicated work has been done to most accurately simulate potential march madness outcomes, usually in the form of creating more and more accurate models for team strength. While this is an interesting problem, I chose a time efficient a reliable approach for simulating brackets and borrowed [TeamRankings](https://www.teamrankings.com/ncb/) power rankings as they perform well on [PredictionTracker](https://www.thepredictiontracker.com/bbresults.php) and are publicly available. 

TeamRankings provides a rating as a single number that allows for simple simulations of future matchups. The top ten rankings in the tournament are shown below. For example, to simulation Gonzaga vs Kansas, we can simply subtract Kansas's rating from Gonzaga's rating and get an expected spread (25.9-17.1=8.8). That is, we expect Gonzaga to win by about 9 points. The prediction tracker reports that Gonzaga's predictions have a mean square error of 137.697, or a standard deviation of ~11.7. We can then use this with a normal distribution pdf centered around zero to find an inferred probability for each score result, and therefore a probability for each game outcome. 

Instead of using a gaussian CDF, I use a logistics like function, 1/(1+(2*e)^(-(rating1-rating2)/width)), as it very closely simulates a normal CDF and is analytical, making it much easier to use in some cases. 

![Logistic-like curve.](https://render.githubusercontent.com/view/pdf?color_mode=light&commit=173b29926c662f6ec85d6755d833e79b70dc67f3&enc_url=68747470733a2f2f7261772e67697468756275736572636f6e74656e742e636f6d2f72796d75656c6c652f6d617263684d61646e657373427261636b65742f313733623239393236633636326636656338356436373535643833336537396237306463363766332f6e6f7465626f6f6b732f6f75747075742f6c6f67697369746963735f63757276652e706466&nwo=rymuelle%2FmarchMadnessBracket&path=notebooks%2Foutput%2Flogisitics_curve.pdf&repository_id=347735360&repository_type=Repository#cd8c7ade-bbb2-4a0e-9893-ae7e95000214)

I, uh, accidentally used the "absolute error" figure of 9.5 however, resulting in my simulated bracket picking the favorite to win slightly more often than actually expected. Well, that's what happens when you do a side project real quick during the week haha. I'll probably redo the results, but it's not a big deal.


Team| Rating
-----|-----
Gonzaga|25.9
 Baylor|23.1
 Illinois|21.7
 Iowa|20.9
 Michigan|20.4
 Houston|19.9
 Alabama|18.0
 Villanova|17.9
 Ohio St.|17.5
 Kansas|17.1


# A Monte-Carlo human

## Human bracket data

The easiest way to simulate human brackets would simply be to collate a dataset of brackets, however, because of its competitive nature, march madness brackets are not frequently publicly shared before brackets are due. Information about popular picks is fairly limited. 

Perhaps the best publicly available source of information on march madness brackets comes from yahoo, who reports the pick percentages for each team in each round: [Yahoo's pick distribution](https://tournament.fantasysports.yahoo.com/t1/pickdistribution). For example, Yahoo reports that 98.95% brackets pick Gonzaga, the tournament favorite, to win in the first round, and 44.74% brackets pick Gonzaga to win the final. 
[The notebook directory here has a jury rigged jupyter notebook script to scrape this information.](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/scraping_team_pick_data.ipynb)

[The full pick distribution data is linked here.](https://github.com/rymuelle/marchMadnessBracket/wiki/Yahoo-pick-distribution)

## Building a model human bracket

This information does not tell us how individual brackets are formatted, but it does tell us about the relative abundances of the distribution of brackets. In some ideal world, we could infer information about correlations between picks e.g. Duke pickers might tend to pick UK less for rival reasons, or perhaps more notably, some pickers may tend to favor picking more upsets, while others tend to go more "chalk". 

If this were the case, we could train a more sophisticated model with some stochastic behavior (e.g. a Bayesian Neural Net) to mimic human voters. However, with our limited data, I've chosen to fit a single number to each team, referred to as a power rating, that best explain the final pick distributions.

## 

scraping_team_pick_data.ipynb

