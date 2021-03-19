# Making a computer bracket

Innumerable approaches have been made to create the optimal computer selected bracket for march madness. This is yet another unasked for addition to that innumerable list.

The goal of this approach is not to predict which teams were most likely to get upset, or what outcomes were most likely, but to play the game and pick a bracket most likely to win vs human picked brackets. There are three main parts: 1. simulating realistic march madness outcomes 2. creating a model of human brackets 3. finding the bracket that gives you the best chance to win the simulated events vs simulated human brackets.

# Simulating march madness outcomes

Lots of dedicated work has been done to most accurately simulate potential march madness outcomes, usually in the form of creating more and more accurate models for team strength. While this is an interesting problem, I chose a time efficent a reliable approach for simulating brackets and borrowed [TeamRankings](https://www.teamrankings.com/ncb/) power rankings as they perform well on [PredictionTracker](https://www.thepredictiontracker.com/bbresults.php) and are publicly available. 

TeamRankings 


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

