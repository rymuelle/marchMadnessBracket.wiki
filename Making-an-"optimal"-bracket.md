# Making a computer bracket

Innumerable approaches have been made to create the optimal computer selected bracket for march madness. This is yet another unasked for addition to that innumerable list.

The goal of this approach is not to predict which teams were most likely to get upset, or what outcomes were most likely, but to play the game and pick a bracket most likely to win vs human picked brackets. There are two main steps: 1. creating a model of human brackets 2. finding the bracket that gives you the best chance to win vs said human brackets.


# Making a Monte-Carlo human

## Human bracket data

The easiest way to simulate human brackets would simply be to collate a dataset of brackets, however, because of its competitive nature, march madness brackets are not frequently publicly shared before brackets are due. Information about popular picks is fairly limited. 

Perhaps the best publicly available source of information on march madness brackets comes from yahoo, who reports the pick percentages for each team in each round: [Yahoo's pick distribution](https://tournament.fantasysports.yahoo.com/t1/pickdistribution). For example, Yahoo reports that 98.95% brackets pick Gonzaga, the tournament favorite, to win in the first round, and 44.74% brackets pick Gonzaga to win the final. 

The notebook directory here has a jury rigged jupyter notebook script to scrape this information: `scraping_team_pick_data.ipynb`. 



This information does not tell us how individual brackets are formatted, but it does tell us about the relative abundances of the distribution of brackets 

scraping_team_pick_data.ipynb

