import assert from 'node:assert/strict';
import test from 'node:test';
import { groupPostTranslations, selectPostsForLocale, type LanguagePost } from '../src/utils/post-languages.ts';

const slugs = (posts: LanguagePost[]) => posts.map((post) => post.slug);

test('each locale gets one matching translation plus all single-language posts', () => {
  const posts: LanguagePost[] = [
    { slug: 'pair-ko', language: 'ko', translations: { ko: 'pair-ko', en: 'pair-en' } },
    { slug: 'only-ko', language: 'ko' },
    { slug: 'pair-en', language: 'en', translations: { ko: 'pair-ko', en: 'pair-en' } },
    { slug: 'only-en', language: 'en' },
  ];
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'ko')), ['pair-ko', 'only-ko', 'only-en']);
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'en')), ['only-ko', 'pair-en', 'only-en']);
});

test('missing or unpublished counterpart never hides the available post', () => {
  const posts: LanguagePost[] = [{ slug: 'visible-ko', language: 'ko', translations: { en: 'missing-en' } }];
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'en')), ['visible-ko']);
  assert.deepEqual(
    groupPostTranslations(posts).map((group) => group.map((post) => post.language)),
    [['ko']]
  );
});

test('a one-way translation reference still deduplicates both languages', () => {
  const posts: LanguagePost[] = [
    { slug: 'ko', language: 'ko' },
    { slug: 'en', language: 'en', translations: { ko: 'ko' } },
  ];
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'ko')), ['ko']);
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'en')), ['en']);
});

test('a reference to the wrong language does not hide an unrelated article', () => {
  const posts: LanguagePost[] = [
    { slug: 'first', language: 'ko', translations: { en: 'second' } },
    { slug: 'second', language: 'ko' },
  ];
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'en')), ['first', 'second']);
});

test('self references and reverse links do not duplicate or reorder selected posts', () => {
  const posts: LanguagePost[] = [
    { slug: 'first', language: 'en' },
    { slug: 'en', language: 'en', translations: { en: 'en', ko: 'ko' } },
    { slug: 'ko', language: 'ko', translations: { en: 'en', ko: 'ko' } },
    { slug: 'last', language: 'ko' },
  ];
  assert.equal(groupPostTranslations(posts).length, 3);
  assert.deepEqual(slugs(selectPostsForLocale(posts, 'ko')), ['first', 'ko', 'last']);
});

test('selection leaves input records and ordering unchanged', () => {
  const posts: LanguagePost[] = [
    { slug: 'ko', language: 'ko', translations: { en: 'en' } },
    { slug: 'en', language: 'en' },
  ];
  const snapshot = structuredClone(posts);
  selectPostsForLocale(posts, 'en');
  groupPostTranslations(posts);
  assert.deepEqual(posts, snapshot);
});
