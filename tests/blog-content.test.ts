import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';
import { load } from 'js-yaml';
import katex from 'katex';

function article(slug: string) {
  const file = new URL('../src/data/post/' + slug + '.md', import.meta.url);
  const source = readFileSync(file, 'utf8').replaceAll('\r\n', '\n');
  const header = source.match(/^---\n([\s\S]*?)\n---\n/);
  assert.ok(header, slug);
  const meta = load(header[1]) as Record<string, unknown>;
  const body = source.slice(header[0].length);
  const fences = /^```[^\n]*\n[\s\S]*?^```$/gm;
  const code = body.match(fences) ?? [];
  const prose = body.replace(fences, '');
  const formulas = prose.match(/\$\$[\s\S]*?\$\$|\$[^$\n]+\$/g) ?? [];
  const images = [...prose.matchAll(/(?:!\[[^\]]*\]\(|<img src=")(\/assets\/[^")]+)/g)].map((m) => m[1]);
  const sections = [...prose.matchAll(/^(#+) /gm)].map((m) => m[1]);
  return { meta, prose, code, formulas, images, sections };
}

const translated = ['rotating-objects', 'efficient-blur-rendering', 'android-blur-view-within-multi-windows'];
for (const slug of translated) {
  test(slug + ' keeps the same examples, math and heading levels in both languages', () => {
    const en = article('graphics/' + slug);
    const ko = article('graphics/' + slug + '-ko');
    assert.equal(en.meta.language, 'en');
    assert.equal(ko.meta.language, 'ko');
    assert.equal(ko.meta.translatedFrom, 'en');
    assert.deepEqual(en.meta.translations, { en: slug, ko: slug + '-ko' });
    assert.deepEqual(ko.meta.translations, en.meta.translations);
    assert.deepEqual(ko.meta.publishDate, en.meta.publishDate);
    assert.deepEqual(ko.sections, en.sections);
    assert.deepEqual(ko.images, en.images);
    assert.deepEqual(ko.formulas, en.formulas);
    assert.deepEqual(ko.code, en.code);
    assert.doesNotMatch(ko.prose, /\(그림\)|`\$/);
  });
}

for (const slug of [...translated.map((item) => 'graphics/' + item), 'machine-learning/neural-network']) {
  test(slug + ' renders math and has local figures', () => {
    const { prose, formulas, images } = article(slug);
    assert.ok(images.length && formulas.length);
    assert.doesNotMatch(prose, /\(그림\)|`\$/);
    for (const image of images) {
      assert.ok(existsSync(new URL('../public' + image, import.meta.url)), image);
    }
    for (const math of formulas) {
      const displayMode = math.startsWith('$$');
      const delimiter = displayMode ? 2 : 1;
      katex.renderToString(math.slice(delimiter, -delimiter), { displayMode, throwOnError: true });
    }
  });
}
