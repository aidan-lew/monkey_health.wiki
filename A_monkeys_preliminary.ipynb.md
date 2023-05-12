# Preliminary Monkey Dataset Analysis
## Purpose
***To make a preliminary assessment of population-level biomarker levels and to see what methods might be best for making health predictions***

## Methods
1.) Seaborn distribution visualization

2.) UMAP clustering

## Findings
With such an immense amount of data, UMAP is not an extremely helpful tool for looking at individual differences in monkeys. In fact, the only information it can tell us in this case is whether or not the data shows clustering at all, or if it is homogenous (as an aside, this is the same for other clustering methods not shown here like using a dendrogram to cluster the data). The immensity of the data also proves troublesome for simple visualization methods like distribution plots, as on a population scale there is no significant difference between the different demographic groups for biomarker distribution. One might try to cluster and see patterns using reduced amounts of data, but even then, I believe that with this amount of information, there is no great way to visualize the relationships within the data.