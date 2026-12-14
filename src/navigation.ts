import type { Locale } from './i18n';
import { profileLinks } from './data/profile-links';

export const pageTitles = {
  resume: 'Resume',
  lab: 'Lab',
  blog: 'Blog',
} as const;

const labels = {
  en: {
    home: 'Home',
    ...pageTitles,
    sitemap: 'Sitemap',
    connect: 'Connect',
    email: 'Email',
    rights: 'All rights reserved.',
  },
  ko: {
    home: '홈',
    resume: '이력서',
    lab: '프로젝트',
    blog: '블로그',
    sitemap: '사이트맵',
    connect: '연락처',
    email: '이메일',
    rights: '모든 권리 보유.',
  },
} as const;

const localPath = (locale: Locale, path = '') => `/${locale}${path}`;

export const getHeaderData = (locale: Locale = 'en') => ({
  links: Object.entries(pageTitles).map(([slug, text]) => ({
    text,
    href: localPath(locale, `/${slug}`),
  })),
  actions: [], // Removed Download CV button
});

export const getFooterData = (locale: Locale = 'en') => ({
  links: [
    {
      title: labels[locale].sitemap,
      links: [
        { text: labels[locale].home, href: localPath(locale) },
        { text: labels[locale].resume, href: localPath(locale, '/resume') },
        { text: labels[locale].lab, href: localPath(locale, '/lab') },
        { text: labels[locale].blog, href: localPath(locale, '/blog') },
      ],
    },
    {
      title: labels[locale].connect,
      links: [
        { text: 'GitHub', href: profileLinks.github },
        { text: labels[locale].email, href: `mailto:${profileLinks.email}` },
      ],
    },
  ],
  secondaryLinks: [],
  socialLinks: [
    { ariaLabel: 'Github', icon: 'tabler:brand-github', href: profileLinks.github },
    { ariaLabel: 'Email', icon: 'tabler:mail', href: `mailto:${profileLinks.email}` },
  ],
  footNote: `
    <a class="text-blue-600 underline dark:text-muted" href="${profileLinks.github}">Artrointel</a>. ${labels[locale].rights}
  `,
});

export const headerData = getHeaderData('en');
export const footerData = getFooterData('en');
