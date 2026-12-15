import { existsSync } from 'node:fs';
import { z, defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';

const metadataDefinition = () =>
  z
    .object({
      title: z.string().optional(),
      ignoreTitleTemplate: z.boolean().optional(),

      canonical: z.string().url().optional(),

      robots: z
        .object({
          index: z.boolean().optional(),
          follow: z.boolean().optional(),
        })
        .optional(),

      description: z.string().optional(),

      openGraph: z
        .object({
          url: z.string().optional(),
          siteName: z.string().optional(),
          images: z
            .array(
              z.object({
                url: z.string(),
                width: z.number().optional(),
                height: z.number().optional(),
              })
            )
            .optional(),
          locale: z.string().optional(),
          type: z.string().optional(),
        })
        .optional(),

      twitter: z
        .object({
          handle: z.string().optional(),
          site: z.string().optional(),
          cardType: z.string().optional(),
        })
        .optional(),
    })
    .optional();

const postFilesById = new Map<string, string>();

const postCollection = defineCollection({
  loader: glob({
    pattern: ['**/*.md', '**/*.mdx'],
    base: 'src/data/post',
    generateId: ({ entry, base }) => {
      // Folders organize sources; filenames remain the public IDs and URL slugs.
      const id = entry
        .split(/[\\/]/)
        .pop()!
        .replace(/\.(md|mdx)$/i, '');
      const previous = postFilesById.get(id);
      if (previous && previous !== entry && existsSync(new URL(encodeURI(previous), base))) {
        throw new Error('Blog filenames must be unique: ' + previous + ' and ' + entry);
      }
      postFilesById.set(id, entry);
      return id;
    },
  }),
  schema: z.object({
    publishDate: z.date().optional(),
    updateDate: z.date().optional(),
    draft: z.boolean().optional(),

    title: z.string(),
    excerpt: z.string().optional(),
    image: z.string().optional(),

    category: z.string().optional(),
    tags: z.array(z.string()).optional(),
    author: z.string().optional(),
    language: z.enum(['ko', 'en']).optional(),
    translatedFrom: z.enum(['ko', 'en']).optional(),
    translations: z
      .object({
        ko: z.string().optional(),
        en: z.string().optional(),
      })
      .optional(),

    series: z
      .object({
        root: z.string(),
        order: z.number().int().nonnegative(),
        title: z.string(),
      })
      .optional(),
    metadata: metadataDefinition(),
  }),
});

export const collections = {
  post: postCollection,
};
