# Preliminary Monkey Dataset Analysis
## Purpose
***To make a preliminary assessment of population-level biomarker levels and to see what methods might be best for making health predictions***

## Methods
The simple visualizations used the `seaborn` package and `matplotlib`. The clustering method used is a dimensionality reduction strategy called `UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction`. UMAP works by vectorizing each feature making an n-dimensional manifold where n=the amount of features in the dataset. The manifold is then smashed onto 2 dimensions and points are separated by how similar/close they were in the original manifold. The big take away is: the closer the points are, the more similar they are. Meaning, if monkeys show discrete responses to radiation, for instance, we might expect to see 272 different clusters (one per monkey). There could also be clustering between sex, age, dose, etc. but in reality, we saw a homogenous clustering pattern like so:
<img width="858" alt="Screenshot 2023-05-12 at 3 47 46 PM" src="https://github.com/aidan-lew/monkey_health/assets/67328773/43354039-35ea-43c7-b381-c64caad8b5cc">

There really are no discrete clusters forming, and the small group to the bottom left is most likely outlier datapoints that can be found in the data.

## Findings
With such an immense amount of data, UMAP is not an extremely helpful tool for looking at individual differences in monkeys. In fact, the only information it can tell us in this case is whether or not the data shows clustering at all, or if it is homogenous (as an aside, this is the same for other clustering methods not shown here like using a dendrogram to cluster the data). The immensity of the data also proves troublesome for simple visualization methods like distribution plots, as on a population scale there is no significant difference between the different demographic groups for biomarker distribution. One might try to cluster and see patterns using reduced amounts of data, but even then, I believe that with this amount of information, there is no great way to visualize the relationships within the data.