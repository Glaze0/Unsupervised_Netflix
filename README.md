# Netflix-Style Intelligence: Grouping Movies with Unsupervised Learning

Netflix rows like "Because you watched…", "Kids" or "Stand-up" are not tagged by hand for every title. This project asks how a computer could put **5,000+ Netflix movies into groups of similar movies** using only a few numbers about each one. It does this with two clustering methods, **K-Means** and **Hierarchical (Agglomerative) clustering**, and then compares the results with how an AI chatbot groups the same movies by their titles.

## Contents

| File | What it is |
|---|---|
| `movie_groups_netflix_clustering.ipynb` | The notebook with all the code (works in Google Colab or Jupyter) |
| `NetFlix.csv` | Netflix titles dataset (7,787 rows: movies and TV shows, added up to Jan 2021) |
| `README.md` | This file |

## Dataset

`NetFlix.csv` has one row per title with these columns:
`show_id, type, title, director, cast, country, date_added, release_year, rating, duration, genres, description`.

Only rows where `type == "Movie"` are used (5,377 movies).

## Features

The model only sees **4 numbers** per movie. It never sees genre names.

| Feature | How it is built |
|---|---|
| `minutes` | Running time from the `duration` column |
| `release_year` | As given |
| `maturity` | Age rating on a 0–3 scale: 0 = kids (G, TV-Y, TV-G…), 1 = PG, 2 = teens (PG-13, TV-14), 3 = adults (R, TV-MA, NR…) |
| `n_genres` | Number of genre tags the movie has |

After cleaning (removing movies with no age rating and keeping runtimes from 40 to 240 minutes), **5,225 movies** remain.

## Project steps

1. **Load the data.** Read the CSV and keep only the movies.
2. **Engineer features.** Turn text like `"TV-MA"` and genre lists into the 4 number columns above. Ask an AI chatbot to group 12 sample movies by their titles, so there is a "human-like" grouping to compare with later.
3. **K-Means by hand.** Run the algorithm step by step on 8 movies with 2 features: *place* centres → *assign* each movie to the nearest centre → *move* each centre to the average of its group → *repeat* until nothing moves.
4. **Scaling.** Show that K-Means on raw columns lets `minutes` (range 40–237) outweigh `maturity` (range 0–3), so no kids group appears. Fix this with `StandardScaler`, so every column has mean 0 and spread 1.
5. **Choosing K.** Use the elbow method (inertia for K = 1…10). There is no sharp corner, only a gentle bend at 4–6, so **K = 5** is chosen as a judgement call. Groups are named afterwards by looking at their most common genre tags.
6. **Hierarchical clustering.** Draw a dendrogram of 40 random movies (Ward linkage), cut it into groups, then run `AgglomerativeClustering` on all movies with 5 groups.
7. **Compare.** Cross-tabulate K-Means groups against hierarchical groups, and compare both with the AI's title-based grouping.

## Results

**K-Means groups (K = 5, scaled features):**

| Group | Name | Movies | Avg minutes | Avg year | Avg maturity | Most common genres |
|---|---|---|---|---|---|---|
| 0 | Recent grown-up films | 2,201 | 98 | 2015 | 2.7 | International, Dramas, Comedies |
| 1 | Long international dramas | 1,003 | 135 | 2012 | 2.1 | International (79%), Dramas (66%) |
| 2 | Short stand-up and documentaries | 922 | 84 | 2015 | 2.8 | Stand-Up Comedy, Documentaries |
| 3 | Short kids and family films | 811 | 83 | 2015 | 0.7 | Children & Family (50%) |
| 4 | Classics | 288 | 116 | 1981 | 2.0 | Dramas, Classic Movies |

**Elbow (inertia):** K=1: 20,900 · K=3: 12,552 · K=5: 8,392 · K=7: 6,714 · K=10: 5,400

**K-Means vs hierarchical:** the kids, stand-up/documentary and long-drama groups mostly agree (70–75% of each K-Means group falls into a single hierarchical group). The largest group, recent grown-up films, splits almost in half (52%).

**Key takeaways**
- **Scale your features.** Without scaling, the column with the biggest numbers decides the groups.
- **K is a judgement.** The elbow is often gentle. Pick a K whose groups you can name and that differ from each other, or use the number the business needs.
- **Clusters are a useful way to sort, not a discovery of nature.** K-Means always returns exactly K groups, even when the data doesn't form clear clumps.
- **The model finds groups; people give them meaning.** Genre tags were never used to build the groups, only to name them afterwards.
- **Numbers vs meaning.** The AI groups movies by what the titles mean (documentary, animation). The model groups them by numbers you can check. For example, *Let It Fall* (144 min) lands in a "short" group, because a group depends on several numbers, not just length.

## How to run

**Google Colab**
1. Open [colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook* → choose `movie_groups_netflix_clustering.ipynb`.
2. Upload `NetFlix.csv` with the Files panel on the left, or run the upload cell in the notebook.
3. *Runtime → Run all*.

**Locally (Jupyter / VS Code)**

```bash
pip install pandas numpy scikit-learn scipy matplotlib jupyter
jupyter notebook movie_groups_netflix_clustering.ipynb
```

Keep `NetFlix.csv` in the same folder as the notebook.

The notebook uses `SEED = 42`, so results are reproducible. `check()` cells print ✅ when a number matches the expected result.

## Tech stack

Python · pandas · NumPy · scikit-learn (`KMeans`, `AgglomerativeClustering`, `StandardScaler`) · SciPy (`linkage`, `dendrogram`, `fcluster`) · Matplotlib

## Ideas to extend

- Add more features: country, language, director, or text features from `description` (e.g. TF-IDF).
- Use PCA to reduce dimensions and visualise the clusters in 2D.
- Try other ways to choose K, such as silhouette score.
- Repeat the analysis on TV shows only (count seasons instead of minutes).
- Try other linkage rules (single, complete, average) and compare the dendrograms.

## Acknowledgements

Based on the Masai School Construct Day workshop *"Netflix-Style Intelligence: Group Movies Using Unsupervised Learning"* (29 Nov 2026). Dataset: the public Netflix Movies and TV Shows dataset (titles up to 2021).
