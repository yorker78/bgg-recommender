# A board game recommender in PyTorch

Billy York. The code and results are in the [README](../README.md), and the demo is at [billyyork.com/bgg-recommender](https://www.billyyork.com/bgg-recommender/).

## 1. The problem

### What I set out to build

This is a Board Game Recommendation System using a two-tower deep learning architecture to form the recommendations. I had previously attempted making a simpler MLP based Recommendation System for my graduate study on this topic, but during the course I sidetracked myself chasing down a memory leak in polars and ran out of time.

### Testing on users the model has never seen

Recommendation systems need to simulate "live" data, so withholding a subset of users creates synthetic "live" data to measure the quality of the trained recommendation system. This system held out 20% of users from training and validation entirely. For each held-out user, the model is given about 70% of their ratings and scored on the other 30%. Also, the model never sees a user id so it can't memorize individual users; instead users are the combined list of their rated games. A second, separate group of users is also removed from training. This validation set decides when training stops.

### The score to beat

Simple popularity is a standard baseline to measure a bespoke recommendation system against, and this project uses two versions of it. For predicting ratings, the simplest model predicts each game's average rating (R2 0.2588). This system took that a step further using a per-user offset to account for how generously each user rates: if someone only rates games they like and all of their ratings are very high, their predictions are shifted up to match. That simple model scored an R2 of 0.4169, already well above the kNN from my earlier project (0.2689), which averaged its neighbors' raw ratings without accounting for how generous each of them was. So the offset baseline, not kNN, became the bar to clear. kNN and SVD were still compared against the rating model on the kNN project's own subset of the data, but as competing systems, not the bar. For recommending games, the baseline is recommending the most-rated games to everyone. It is important to beat simple popularity to obtain catalog coverage, finding users for items in the catalog's long tail of popularity. It also introduces serendipity into the system, but more on that later.

## 2. Predicting ratings

### How the rating model works

The first step is to create a system that will predict how a user will rate a given game. This itself is not a recommendation, but it is a good stepping stone to build on. The data consists of users, games, and a rating at their intersection if a user has rated the game. A game vector is an embedding of a game into numbers that the model tunes as part of its training. It combines a learned vector for the game itself, a linear layer over its features (complexity, player counts, playtime, mechanics, and themes), and the average of its designers', artists', and publishers' vectors. A user vector is an average of the game vectors the user has rated, weighted by how far each rating is above or below what that game usually gets. In essence, to the system, a user is nothing more than the average of the games they have rated. To predict a rating, the model starts from the game's baseline, adds the user's offset, and adds the dot product of the user vector and the game vector, which is large when the user tends to like games like this one. A small neural network head on top can then adjust that prediction.

### Building it in stages

Once a basic model was set up with the embeddings, different experiments could be run to determine the direction of the architecture. Feature engineering, different architecture styles, and different hyperparameters could be tested and compared. The primary point of comparison is R2, the squared coefficient of correlation between predicted and actual ratings. This number is a proxy measure of "If a user rates this game, how close will it be to what the rating system predicted?" An addition earned its place when it raised R2 across three random seeds. Content features with a small head (0.4485) already beat the per-user offset bar (0.4169). Showing the head which games a user had rated (0.4644), and how much evidence it had through their history length and offset (0.4671), each added a little. Attention gave the biggest single step (0.4826): instead of using one user vector for every prediction, it weights the user's history toward the games most similar to the game being predicted. Its learned scale starts at zero, so it begins as a plain average and only sharpens if that helps. Finally, designers, artists, and publishers brought it to 0.4980.

| Rating model | R2 |
| --- | --- |
| Average rating of each game | 0.2588 |
| kNN from the earlier project | 0.2689 |
| Game averages plus a per-user offset | 0.4169 |
| Content features and a small head | 0.4485 |
| + which games the user rated | 0.4644 |
| + history length and offset | 0.4671 |
| + attention | 0.4826 |
| + designers, artists, and publishers | 0.4980 |

### A lucky seed

There were issues discovered during this early experimental phase, like "lucky" seeds which could show incredible improvement, only for other random seeds to produce more realistic numbers. One configuration scored an R2 of 0.4792 on its first seed, but 0.3364 and 0.3991 on two others, with some predictions as low as -579 on a 1 to 10 scale. The learning rate was too high, and lowering it fixed the problem. Afterwards, every comparison was run on three seeds and judged on the average. Separately, a few engineered features, embedded descriptions and a few ratios of similar features, were dropped from the rating model because they made no measurable difference.

## 3. From ratings to recommendations

### Predicting ratings is not recommending

I started the recommendation step by ranking games by their predicted rating and scoring the top 10. It placed 0.078 held-out liked games in the top 10 versus 0.613 for the baseline popularity recommender from a sample of about 10,000 users. Predicting game ratings and recommending games are two different tasks. A rating predictor is only trained on games a user chose to rate. A ranked recommender has to find liked games from the catalog. When a near-identical network to the rating model, just without the attention layer, was retrained to rank liked games above games drawn at random, it was able to place about 0.88 liked games in the top 10, showing the network architecture wasn't the issue.

### Measuring a list of ten

Measuring the recommendations is done by counting how many of a user's held-out liked games, games with a rating of 8 or higher, end up in their top 10, then averaging across users. Recall@50, the share of a user's held-out liked games found in their top 50, gives a second view. This is only a proxy measure; it's possible a recommendation on the list is a very good one for the given user, they just haven't tried it yet. It also doesn't have any negative weighting for bad recommendations. The biggest gap is that people mostly rate games they have already found, so every hit is a game the user already knew about, and the measure naturally favors popular games. That's why I also track hits outside the 100 most-rated games and the number of distinct games recommended.

### The two-tower model

In my recommender systems class, the projects ran a week or two behind the lectures, so we read YouTube's 2016 recommendation paper the same week I was building the kNN project. The paper treats a user as a combination of what they have watched. I wanted to bring that into kNN: games embedded in a vector space sit near similar games, so combine a user's rated games into a single "ideal game" in that same space, then find the games closest to it. I first got to build that in my deep learning project, and this model grows out of it.

The model has two halves, or towers. The game tower turns each game's features into a vector with a linear layer, plus a learned vector shared by games in the same family. The user tower is a small two-layer network. It takes the games a user has rated, as a rating-weighted average where below-average ratings count against a game, a plain average, and the number of games rated, and turns them into the user's "ideal game". Recommendations are the games whose vectors are closest to that ideal game. Both towers train together, and since there are no user ids, the model works for anyone, including a new visitor to the demo.

The YouTube paper compares vectors with a dot product. I used cosine instead, with a learned temperature, which was Claude's suggestion, because raw cosine scores have too narrow a range to train well. In testing, cosine won (0.965 vs 0.917 liked games in the top 10).

### Negatives

Negatives are games drawn from the catalog at random, regardless of whether a user has rated them. Training pushes a user's liked games above them, so the model learns what a user didn't pick, a key difference between a rating predictor and a recommender. Which games get drawn matters. Drawn uniformly, most negatives are obscure games, so the model can score well just by preferring popular ones. Drawing them in proportion to the number of ratings, raised to a power of 0.25, means well-known games also turn up as examples of what a user didn't pick, which forces the model to learn taste instead. Liked games in the top 10 rose from 0.920 to 0.996, the number of distinct games recommended went from 1,321 to 2,175, and the share of recommendations among the 100 most-rated games fell from 73% to 68%. Pushing it too far backfires: at a power of 1.0, drawing purely by popularity, accuracy collapsed to 0.359.

### What improved the recommender

Each change was added on top of the one before and scored as the mean of three seeds on all 61,131 held-out users. Liked games in the top 10 went from 0.635 for the most popular games, to 0.898 for the plain two-tower, 0.920 with game descriptions and ratios, 0.996 with negatives drawn by popularity, 1.032 with a learned vector per game family, 1.088 after tuning to 1,024 negatives and a learning rate of 0.003, and 1.136 with a wider user tower given more time to train. After the two-tower itself, popularity-weighted negatives were the biggest single jump. The final model finds about 1.8 times as many liked games as recommending the most popular ones, and about 0.35 of those hits per user come from outside the 100 most-rated games, where popularity can never score. Tuning first bought accuracy at some cost in variety, cutting the number of distinct games recommended from 2,832 to 2,093, but the longer training won it back: the final model recommends 3,256.

| Model | Liked games in the top 10 | Recall@50 | Hits beyond the 100 best-known games | Recommendations among those 100 | Different games recommended |
| --- | --- | --- | --- | --- | --- |
| Most popular games | 0.635 | 0.285 | 0.000 | 100% | 49 |
| Two-tower | 0.898 | 0.402 | 0.208 | 75% | 1,266 |
| + game descriptions and ratios | 0.920 | 0.409 | 0.226 | 73% | 1,321 |
| + negatives drawn by popularity | 0.996 | 0.421 | 0.267 | 68% | 2,175 |
| + a learned vector per game family | 1.032 | 0.435 | 0.308 | 65% | 2,832 |
| + tuned (1,024 negatives, learning rate 0.003) | 1.088 | 0.441 | 0.303 | 71% | 2,093 |
| **+ a wider user tower, trained for longer** | **1.136** | **0.455** | **0.349** | **67%** | **3,256** |

## 4. What did not work

### One ideal game or several

I wanted to recognize players can have different tastes, so if they like both portable, quick party games and heavy, dense strategy games, I didn't want their "ideal game" to be cancelled out trying to be in the middle. The gap is real: users with focused tastes score a recall@50 of 0.456, against 0.374 for users with varied tastes. I tried two ways of splitting users' tastes into separate vectors. The first clustered a user's history after training, using k-means, DBSCAN, HDBSCAN, agglomerative clustering, and BoardGameGeek's own categories, and none of them helped. The second, a MultiTower model, learned several interest vectors per user during training. A user's interests collapsed into nearly the same vector (0.97 alike) until a small diversity penalty kept them apart. It helped a little at first, but once the single-vector model was tuned, MultiTower scored 0.953 to 0.965 liked games in the top 10, against 0.984 to 1.004 for a single vector. This seemed to be because, generally speaking, the game vectors sit close together: on average, any two games already had a cosine similarity of 0.63, leaving little room for separate clusters. My guess is also that splitting users with a lot of data into multiple smaller users meant noisier training.

### Ideas that made no difference, and one that did

There were plenty of experiments that did not pan out. Per-game rating stats (average rating and its standard deviation) and user rating spread (how much of the 1-10 scale the user rates with) did little for the models, likely because the game vectors and the rating-weighted user average already capture that information. Changing the vector size made no difference. The demo's visitors pick only a handful of games, while the model trained on users with hundreds of ratings, so I tried cutting some training users' histories down to a few games. It didn't improve recommendations for users with only 3 to 10 games. Weight decay made no difference either: the same seed scored 1.149 with it and 1.145 without. One idea I had written off turned out to work. A wider user tower (128 instead of 64) looked like it did nothing, but those runs stopped after a few epochs without improvement, and the validation score jumps by about 0.03 from one epoch to the next, so they were stopping on noise. Given more patience, the wider tower trained for 70 to 130 epochs and beat the tuned model on every measure. I changed width and patience together, so I can't fully separate them, but going wider again, to 256, didn't help. Together, these show that handing the model more statistics wasn't the answer, and that stopping too early can hide a real gain. Most of the gains came from changing what it learns from: the negatives, the family vectors, and the descriptions.

### Pleasant surprises

Recommenders have the nigh impossible extra task of not just recommending something a user would like, but recommending something novel a user would like. Serendipity, a recommendation that is both accurate and completely new to the user, is a nice goal to have but difficult to train for. There is no way to label a dataset such that a recommendation is both surprising and relevant. If a user has rated a game, then it isn't surprising; if it's surprising, the data can't confirm if it's relevant. The proxy measure is to invert popularity. This is done by finding games a user likes which are not among the 100 most rated and seeing if they are recommended when in that user's held-out test set. Additionally, useful ways of gaining insight into serendipity effectiveness are catalog coverage (the number of distinct games recommended across all users) and the percentage of all recommendations that come from the top 100. Measuring serendipity in this way allows me to track it as I train for accuracy. This led to my own pleasant surprise when testing popularity-weighted negatives; both serendipity (hits beyond the top 100) and accuracy improved, from 0.226 to 0.267 and 0.920 to 0.996 respectively.

## 5. Data and responsibility

### Where the data comes from

BoardGameGeek's XML API terms now prohibit using the API or its data to train AI or LLM systems, and since 2025 the API requires registration. Where exactly a non-LLM deep learning model falls on the AI or not AI side of things isn't something I felt like messing with. This meant no API connection for live data; instead it uses a static dataset from 2021. This dataset comes from Kaggle and is licensed under CC BY-SA 3.0, meaning I should be fine to use it in the manner that I am. There are other datasets collected before their policy change, but they don't carry an open license in Kaggle; they defer to BoardGameGeek's XML API terms via a hyperlink, implying they are always subject to the most up-to-date XML API terms. I decided it would not be worth the risk to use these other datasets. The chosen dataset still comes with a few licensing particulars. First, this repository is not redistributing the dataset. Second, the model weights, which have to be public for the demo to run in a browser, and the model demo are both built from the dataset and are therefore licensed under the same CC BY-SA 3.0.

### The 2021 cut-off

The cost in terms of this project's purpose is that I am not able to hook up a data pipeline to the model and show off building a self-training system end-to-end. For the model, this simply means there is a hard limit on how current its recommendations can be, and its relevance degrades year over year as newer games get released. What the project is demonstrating doesn't depend on the year; it's about showing architecture, evaluation, and going beyond a notebook to serve a user-facing system.

## 6. The demo

### From PyTorch to the browser

This model went from a PyTorch training pipeline to running in a demo user's browser simply by exporting the data to the appropriate forms. Since it's all just linear algebra under the hood, it's a matter of translating the mathematical operations, not necessarily the library itself. To do so, I wrote an export script which takes a trained model and dumps the user tower weights and game details into a JSON file, and the game vectors into a binary file letting the whole model be loaded in just over 5 MB. Then I rewrote the user tower and scoring in JavaScript to execute the saved weights. To ensure the model was implemented properly, Claude created a JavaScript test suite to match a fixture made from PyTorch and a Python test to check the exported files can reproduce the Python model's top 10. In the browser it scores in about 9 ms per run.

### Five picks, not five hundred

The model provides recommendations as soon as a user picks the first game. With only a few picks, about three-quarters of its top 10 come from the 100 best-known games, falling to about two-thirds by 20 picks. Even with just 3 game picks, the model beats the baseline popularity recommendations when counting every liked game. This was tested by cutting held-out users' histories down to 3, 5, 10, and 20 picks. Getting to about 10 seems to be the real sweet spot between asking a user to manually input every game they've ever played and the model being able to give meaningful recommendations. Anecdotally, I tested this on two test users from my board game group and it was around 5 games that the recommendations started to be meaningful to them. About half the list was games they were interested in but hadn't played.

### Watching two people use it

Those two initial demos revealed some needed usability changes. The search bar and suggested picks seemed to be in conflict with each other. Using the "Starter Sets" cleared their previous input picks and the testers didn't notice at first. The hidden gem slot offered a slightly different edition of a top 100 game. A tester felt the page lacked a "conclusion". The testers commented on recommendations for games they had already heard of and wanted to try. Lastly, they experienced a bit of confusion around not being able to pick games released after 2021. In the demo that is live now, the search box and tappable suggestions are merged into a single step explaining that either can be used to pick a game. "Starter Sets" add to picks instead of replacing them. The hidden gem skips editions and spin-offs of a user's picks and of the 1,000 best-known games. The page ends with a shortlist, games the user marked as "want to try", and a call to action to save the link so a user can return to their list. The page explains that there are no games after 2021.

## 7. Looking back

### Who wrote what

I wrote the various models, the export script, and the in-browser scoring system. Claude built the training and evaluation systems around them. We both contributed to feature engineering efforts. I felt this was fine as I have written training loops, scorers, experimentation setups, and other deep learning support systems in a few of my classes, but I wanted to focus on the model itself and the decisions which go into its architecture. Claude and I collaborated and brainstormed about the choices, with it providing a few ideas that worked, a few that didn't, as well as helping with debugging dimensionality mismatches along the way. As the architecture became more complex, I leaned on Claude more for help with designs unfamiliar to me. Claude also wrote the tests and the demo page, and prototyped ideas in a separate sandbox before I built the ones worth building. Lastly, this report is built from my written answers to about 25 questions about the project. Claude arranged them under headings, added some connecting text, and reviewed it for accuracy.

### Limits

The main limitation is the age and size of the dataset. It comes from a dataset licensed under CC BY-SA 3.0 from before BoardGameGeek reportedly barred AI training on their data. User-item ratings are notoriously sparse, which is part of what makes good recommenders hard to build: in this dataset, only about 0.2% of user-game pairs have a rating. Since the data stops in 2021, when I demoed it to a few people, they searched for newer games and asked where they were. Additionally, it still overrepresents the short head of popularity. It does significantly better at recommending games outside the top 100 than a purely popularity based recommender, but, on average, about 7 of its top 10 come from the top 100.

### Next

Further work on this project would be attempting to generalize the architecture to other types of ratings, such as movies or books. Every new dataset will require its own bespoke feature engineering, but there will be consistent structure, namely the central user-item ratings table. Additionally, adding other signals beyond ratings could improve the model such as wishlisting, a new approach to negative review inference, and an "I have consumed this item, but have not rated it" signal. I would also like to test grokking, where a model generalizes long after it has memorized its training data. It has been shown on synthetic matrix completion, the math behind collaborative filtering, but as far as I could find, not on real ratings. If it holds up, it would most likely help where the data is thin, like a visitor with only a few picks or a game with few ratings. I am not sure there are any pieces I would not have done because even a failed experiment provided information on which directions were worth pursuing and which fell through.
