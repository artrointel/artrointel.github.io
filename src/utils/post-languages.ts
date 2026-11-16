export interface LanguagePost {
  slug: string;
  language?: 'ko' | 'en';
  translations?: { ko?: string; en?: string };
}

/** Group only available translations; reverse links also establish a pair. */
export function groupPostTranslations<T extends LanguagePost>(posts: readonly T[]): T[][] {
  const bySlug = new Map(posts.map((post) => [post.slug, post]));
  const neighbors = new Map(posts.map((post) => [post.slug, new Set<string>()]));
  for (const post of posts) {
    for (const language of ['ko', 'en'] as const) {
      const slug = post.translations?.[language];
      const target = slug ? bySlug.get(slug) : undefined;
      if (!target || target.language !== language) continue;
      neighbors.get(post.slug)!.add(target.slug);
      neighbors.get(target.slug)!.add(post.slug);
    }
  }
  const visited = new Set<string>();
  const groups: T[][] = [];
  for (const post of posts) {
    if (visited.has(post.slug)) continue;
    const group: T[] = [];
    const queue = [post.slug];
    visited.add(post.slug);
    for (let i = 0; i < queue.length; i++) {
      const slug = queue[i];
      group.push(bySlug.get(slug)!);
      for (const neighbor of neighbors.get(slug)!) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
    groups.push(group);
  }
  return groups;
}

/** Prefer the requested language, retaining posts without an available counterpart. */
export function selectPostsForLocale<T extends LanguagePost>(posts: readonly T[], locale: 'ko' | 'en'): T[] {
  const selected = new Set(
    groupPostTranslations(posts).map((group) => (group.find((post) => post.language === locale) ?? group[0]).slug)
  );
  return posts.filter((post) => selected.has(post.slug));
}
