# Feed search integration excerpts

The screen retains one existing post stream and builds a runtime index only
when its post list changes. This avoids rebuilding the corpus for every search
keystroke.

```dart
late final Stream<List<CampusPost>> _postsStream;
List<CampusPost>? _indexedPostSource;
SimilarityIndex? _similarityIndex;

void initState() {
  super.initState();
  _postsStream = PortalRepository.instance.watchPosts();
  _loadApprovedMemberships();
}
```

The index is built from currently published, non-archived feed posts. Empty
queries keep their original order; non-empty queries retain substring hits at
the front and append other posts meeting the similarity cutoff. Existing
organization and category filters are applied afterward.

```dart
if (!identical(_indexedPostSource, allPosts)) {
  _indexedPostSource = allPosts;
  _similarityIndex = SimilarityIndex.build(publishedPosts);
}

final query = _searchQuery.trim().toLowerCase();
final List<CampusPost> searchResults;
final scoreById = <String, double>{};
if (query.isEmpty) {
  searchResults = publishedPosts;
} else {
  final similarityResults = _similarityIndex!.search(query);
  final scores = {
    for (final result in similarityResults) result.postId: result.score,
  };
  scoreById.addAll(scores);
  final positions = {
    for (var index = 0; index < publishedPosts.length; index++)
      publishedPosts[index].id: index,
  };
  final substringPosts = publishedPosts
      .where(
        (post) =>
            post.title.toLowerCase().contains(query) ||
            post.orgCode.toLowerCase().contains(query) ||
            post.location.toLowerCase().contains(query),
      )
      .toList()
    ..sort((left, right) {
      final scoreOrder = (scores[right.id] ?? 0).compareTo(
        scores[left.id] ?? 0,
      );
      if (scoreOrder != 0) return scoreOrder;
      return positions[left.id]!.compareTo(positions[right.id]!);
    });
  final substringIds = substringPosts.map((post) => post.id).toSet();
  final postsById = {for (final post in publishedPosts) post.id: post};
  final similarPosts = similarityResults
      .where(
        (result) =>
            result.score >= 0.15 && !substringIds.contains(result.postId),
      )
      .map((result) => postsById[result.postId]!)
      .toList();
  searchResults = [...substringPosts, ...similarPosts];
}
```

Debug logs report the first three filtered feed results and their cosine
similarities only when `kDebugMode` is true.
