# Making a computer bracket

Innumerable approaches have been made to create the optimal computer selected bracket for march madness. This is yet another unasked for addition to that innumerable list.

The goal of this approach is not to predict which teams were most likely to get upset, or what outcomes were most likely, but to play the game and pick a bracket most likely to win vs human picked brackets. There are three main parts: 1. simulating realistic march madness outcomes 2. creating a model of human brackets 3. finding the bracket that gives you the best chance to win the simulated events vs simulated human brackets.

# Simulating march madness outcomes

Lots of dedicated work has been done to most accurately simulate potential march madness outcomes, usually in the form of creating more and more accurate models for team strength. While this is an interesting problem, I chose a time efficient and reliable approach for simulating brackets and borrowed [TeamRankings](https://www.teamrankings.com/ncb/) power rankings as they perform well on [PredictionTracker](https://www.thepredictiontracker.com/bbresults.php) and are publicly available. 

**Top rated TeamRankings tournament teams**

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


TeamRankings provides a rating as a single number that allows for simple simulations of future matchups. The top ten rankings in the tournament are shown above. For example, to simulation Gonzaga vs Kansas, we can simply subtract Kansas's rating from Gonzaga's rating and get an expected spread (25.9-17.1=8.8). That is, we expect Gonzaga to win by about 9 points. The prediction tracker reports that Gonzaga's predictions have a mean square error of 137.697, or a standard deviation of ~11.7. We can then use this with a normal distribution pdf centered around zero to find an inferred probability for each score result, and therefore a probability for each game outcome. 

Instead of using a gaussian CDF, I use a logistics like function, 1/(1+(2*e)^(-(rating1-rating2)/11.7)), as it very closely simulates a normal CDF and is analytical, making it much easier to use in some cases. 

**Logistic-like curve with 9.5 width (see note below)**

![Logistic-like curve.](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/logisitics_curve.png?raw=true)

**vs Normal CDF**

![Logistic-like curve.](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/norm_v_logistic.png?raw=true
)




**Note:** I, uh, accidentally used the "absolute error" figure of ~9.5 however for my official bracket, resulting in my simulated bracket picking the favorite to win slightly more often than actually expected. This is corrected, but I can't change my bracket :(. The resulting values are based on the 9.5 spread uncertainty, as this is just a hobby and I need to spend more time writing physics than redoing this haha. Either way, the results are similar, even if the picks are different. 




# A Monte-Carlo human

## Human bracket data

The easiest way to simulate human brackets would simply be to collate a dataset of brackets, however, because of its competitive nature, march madness brackets are not frequently publicly shared before brackets are due. Information about popular picks is fairly limited. 

Perhaps the best publicly available source of information on march madness brackets comes from yahoo, who reports the pick percentages for each team in each round: [Yahoo's pick distribution](https://tournament.fantasysports.yahoo.com/t1/pickdistribution). For example, Yahoo reports that 98.95% brackets pick Gonzaga, the tournament favorite, to win in the first round, and 44.74% brackets pick Gonzaga to win the final. 
[The notebook directory here has a jury rigged jupyter notebook script to scrape this information.](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/scraping_team_pick_data.ipynb)

[The full pick distribution data is linked here.](https://github.com/rymuelle/marchMadnessBracket/wiki/Yahoo-pick-distribution)

## Building a model human bracket

This information does not tell us how individual brackets are formatted, but it does tell us about the relative abundances of the distribution of brackets. In some ideal world, we could infer information about correlations between picks e.g. Duke pickers might tend to pick UK less for rival reasons, or perhaps more notably, some pickers may tend to favor picking more upsets, while others tend to go more "chalk". 

If this were the case, we could train a more sophisticated model with some stochastic behavior (e.g. a Bayesian Neural Net) to mimic human voters. However, with our limited data, I've chosen to fit a single rating to each team, as described above, to best fit observed distributions of data.

## Fitting the data

To fit the data, I wrote a simple PyTorch bracket function that maps rating to win probabilities in each round. In other words, it answers the question "what is the chance an x rating team wins in y round given a field of teams with their own ratings?" It must take into account the probability you make said round, and the probabilities of all your potential opponents, so it forms a matrix for each game where column are represented by potential teams on one side of the game and rows are the other. It computes the win probability for each potential matchup, multiplies by the prior probability that said matchup happens give the previous rounds results, and then sums of columns and rows to find the cumulative probabilities for each team winning. 

I then calculate the loss for each round's predicted and observed human pick probabilities and optimize the ratings. I use an MSE loss, which can be improved upon for comparing two probability distributions, but it is fast and easy and results in high quality results. See fit results below:

**Win probabilities (y-axis) for simulation based on TeamRankings vs human rankings:**

![Win probabilities per round for TeamRankings vs humans.](  https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/targeted_vs_sim_single_value_pre_fit.png?raw=true)


**Win probabilities (y-axis) for simulation based on fitted/inferred human rankings  vs human rankings:**

![Win probabilities per round for fitted values vs humans.](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/targeted_vs_sim_single_value_post_fit.png?raw=true)

As we can see, the fit quality is quite high, and the R^2 = 1.00 to two sig digits. We've extracted all the information we can it seems. 


**Top human inferred ratings:**

Team|Infered human rating|TeamRankings|delta
---|---|---|---
Gonzaga|29.81|25.90|3.91
Illinois|25.56|21.70|3.86
Baylor|24.10|23.10|1.00
Michigan|23.27|20.40|2.87
Iowa|21.17|20.90|0.27
Alabama|20.32|18.00|2.32
Ohio St.|20.30|17.50|2.80
Kansas|19.17|17.10|2.07
Texas|19.02|16.50|2.52
Houston|18.88|19.90|-1.02

**Largest rating differential between TeamRankings and human inferred ratings:**

Team|Infered human rating|Computer rating|delta
---|---|---|---
North Texas|1.96|7.90|-5.94
Utah St.|7.41|12.10|-4.69
Rutgers|8.63|13.00|-4.37
Colgate|4.46|8.80|-4.34
Gonzaga|29.81|25.90|3.91
Illinois|25.56|21.70|3.86
Winthrop|9.65|5.80|3.85
Ohio|9.01|5.20|3.81
St. Bonaventure|9.02|12.70|-3.68
MSM/TXSO|0.46|4.00|-3.54

[The full ranking is available here](https://github.com/rymuelle/marchMadnessBracket/wiki/Inferred-human-ratings)


## Simulating a human

Human brackets are simulated by simply using the logistic function and the score diff to assign probabilities to each outcome from an average human's perspective and then randomly picking results. The resultant outcome matches the above plots obviously. This may or may not result in realistic looking brackets, but it results in a human-like population of brackets. I hope to one day have a dataset of actual human brackets to study!


# Making our computer bracket

Finally, we can make a bracket!

I use a genetic algorithm to pick my optimal bracket. The "genetics" for a bracket were represented by a 63 bits (number of games). One boolean value indicated an upset per the computer rankings, the other indicated the favorite wins. 

I then simulated a bracket pool with 20 human players and 50 computer players (since the mailing list went out to 40ish people at the LPC, and I figured the end bracket would be of that order). One epoch featured 100 simulated realistic brackets, and the number of times each computer bracket scored higher than all the human brackets were tallied, as this represents a situation where the computer bracket won the pool. 

Scoring of brackets was then determined by number of wins, with average march madness scores, by [march madness scoring rules](https://www.printyourbrackets.com/bracket-scoring.html), multiplied by 10^-3 added in as a tie breaker, and a small "gradient" to walk up in the cases where starting brackets had no wins at all. This allows the algorithm to be weakly starting position agnostic. It can even be trained from an all "anti-chalk", aka all upsets, computer bracket population situation successfully which normally would be statistically to impossible in a reasonable amount of time as no small amount of  changes will result in a win. 

**Training from anti-chalk:**

![Training from anti-chalk](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/trained_from_anti_chalk.png?raw=true)


The bottom scoring 25% of computer brackets were replaced by combined version of the higher performing brackets, with and then each bit was given a .03% chance to flip. I ran this for 100 epochs before picking the best performing bracket, chosen by looking at the win % minus one sigma uncertainty in the win percentage vs the human brackets since the last time the bracket was in the bottom 25%. That strategy may be dramatically optimized, but it works well for a quick result, and my qualitative investigation revealed that most high performing brackets were highly similar overall anyways. 

The final bracket won ~14% of the time (vs the 20 humans), which over-performs the naive guess of ~5% (1 in 20). Of course, this over-performs based off of an in-perfect computer simulation, so we could expect the real world results to be lower. No systematics are reported. :)

[The bracket](https://fantasy.espn.com/tournament-challenge-bracket/2021/en/entry?entryID=48007455)

We can anthropomorphically try to understand it's strategy by noting it picks Gonzaga to lose to Iowa in the Elite 8! That seems crazy, but it must "see" humans as overrating Gonzaga's chance to lose, and underrating Baylor's chance to win! It also reflects the need for brackets to differentiate themselves to win. Picking the most obvious teams to win is rarely winning, as you end up in a densely populated phase space of brackets. The Baylor win it all phase space was the best phase space in these simulations. 

We can see this in the scoring (per march madness scoring rules: 32 points per round, distributed over games) distributions for the winning computer bracket and human brackets with different conditional results:



**Score distributions:**

![Score distributions](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/score_distributions.png)

**Score distributions if Gonzaga wins:**

![Score distributions if Gonzaga wins](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/score_distributions_gonzaga.png?raw=true)

**Score distributions if Gonzaga does not win:**

![Score distributions if Gonzaga does not win](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/score_distributions_not_gonzaga.png?raw=true)

**Score distributions if Baylor wins:**

![Score distributions if Baylor wins](https://github.com/rymuelle/marchMadnessBracket/blob/main/notebooks/output/score_distributions_baylor.png?raw=true)



# Discussion:

LPC people picked Gonzaga 3 out of 11 times to win it all (expected 4), 4 picked Illinois to win, and only 2 picked Baylor to win. With 11 brackets, I wouldn't be surprised if the overall strategy is slightly different for picking a bracket, as less phase space is taken, but I think the bracket will do well if Baylor does well. 

The main key to improving is more accurate simulation of human brackets (this is probably the main weakness) and march-madness results. The evolutionary algorithm is simple, but it doesn't need to be complex. Since the simple python version only takes 10 min or so to train to the optimal case from the worse possible "anti-chalk" case.

Probably the most interesting thing is to actually pit computer vs computer however. In my test, there is some hint of some interesting features, more on that later perhaps!

## Text representation of round winners for "corrected" spread uncertainty:

[['Gonzaga','Oklahoma','Creighton','Virginia','USC','Kansas','Oregon','Iowa','Michigan','LSU','Colorado','Florida St.','MSU/UCLA','Texas','Connecticut','Alabama','Baylor','Wisconsin','Villanova','Purdue','Texas Tech','Arkansas','Florida','Ohio St.','Illinois','Georgia Tech','Tennessee','Oklahoma St.','SDSU','West Virginia','Rutgers','Houston'],

 ['Gonzaga','Virginia','Kansas','Iowa','Michigan','Florida St.','Texas','Alabama','Baylor','Villanova','Texas Tech','Ohio St.','Illinois','Tennessee','West Virginia','Houston'],

 ['Gonzaga','Iowa','Michigan','Alabama','Baylor','Ohio St.','Illinois','Houston'],

 ['Iowa', 'Michigan', 'Baylor', 'Houston'],

 ['Iowa', 'Baylor'],

 ['Baylor']]

Functionally, this is quite similar to the bracket with a 9.5 uncertainty, but it picks Houston over Illinois for the final 4. 



