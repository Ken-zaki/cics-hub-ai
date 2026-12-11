# Create-post screen integration excerpts

The publish check uses the shared similarity index on non-archived posts from
the same organization. It excludes the edited post, logs the best candidate
only in debug builds, and offers Review or Publish anyway when the shared
threshold is reached.

```dart
Future<bool> _confirmSimilarPostIfNeeded(CampusPost draft) async {
  try {
    final existingPosts = await _repo.watchPosts().first;
    final candidates = existingPosts
        .where(
          (post) =>
              post.orgCode == draft.orgCode &&
              !post.isArchived,
        )
        .toList();
    final index = SimilarityIndex.build(candidates);
    final match = index.mostSimilar(
      '${draft.title} ${draft.description}',
      excludeId: widget.existingPost?.id,
    );
    if (match == null) return true;
    final existingPost = candidates.firstWhere(
      (post) => post.id == match.postId,
    );
    if (kDebugMode) {
      debugPrint(
        '[Duplicate check] top similarity: '
        '${(match.score * 100).toStringAsFixed(1)}% -> ${existingPost.title}',
      );
    }
    if (match.score < DUPLICATE_THRESHOLD) return true;
    if (!mounted) return false;

    final date = existingPost.fullDate.trim().isNotEmpty
        ? existingPost.fullDate
        : existingPost.dateBadge;
    return await showDialog<bool>(
          context: context,
          builder: (context) => AlertDialog(
            title: const Text('A similar post already exists'),
            content: Text(
              '${existingPost.title}\n$date\n'
              'Similarity: ${(match.score * 100).round()}%',
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(context).pop(false),
                child: const Text('Review'),
              ),
              FilledButton(
                onPressed: () => Navigator.of(context).pop(true),
                child: const Text('Publish anyway'),
              ),
            ],
          ),
        ) ??
        false;
  } catch (_) {
    return true;
  }
}
```

The submit path asks before saving a published post:

```dart
if (_isPublished && !await _confirmSimilarPostIfNeeded(post)) return;
await _repo.savePost(post, isNew: widget.existingPost == null);
```
