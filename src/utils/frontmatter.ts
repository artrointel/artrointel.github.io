import { visit } from 'unist-util-visit';
import type { RehypePlugin } from '@astrojs/markdown-remark';

export const responsiveTablesRehypePlugin: RehypePlugin = () => {
  return function (tree) {
    if (!tree.children) return;

    for (let i = 0; i < tree.children.length; i++) {
      const child = tree.children[i];

      if (child.type === 'element' && child.tagName === 'table') {
        tree.children[i] = {
          type: 'element',
          tagName: 'div',
          properties: {
            style: 'overflow:auto',
          },
          children: [child],
        };

        i++;
      }
    }
  };
};

export const lazyImagesRehypePlugin: RehypePlugin = () => {
  return function (tree) {
    if (!tree.children) return;

    visit(tree, 'element', function (node) {
      if (node.tagName === 'img') {
        node.properties.loading = 'lazy';
      }
    });
  };
};

// Repair retired URLs in the rendered copy without rewriting the archived manuscripts.
const armPosts = 'https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/';
const maliImages: Record<string, string> = {
  '4555': '동기식 처리에서 CPU와 GPU가 번갈아 대기하는 구간',
  '6622': 'CPU와 GPU 작업을 겹쳐 처리하는 비동기 pipeline',
  '1016': 'CPU, vertex, fragment 작업을 나누어 처리하는 Mali pipeline',
  '3173': '대기 중인 frame 수에 따른 pipeline throttling',
  '8863': 'VSync와 frame 표시 시점',
  '4403': 'Immediate mode rendering에서 주메모리에 접근하는 과정',
  '6560': 'Tile-based rendering에서 tile memory를 사용하는 과정',
  '3817': '화면에서 새로 기록할 tile만 분홍색으로 표시한 예',
  '8473': 'Mali GPU의 shader core와 tiling unit 구성',
  '1440': 'Midgard shader core의 실행 pipeline 구성',
};

export const archivedMaliRehypePlugin: RehypePlugin = () => (tree, file) => {
  if (!/^mali-gpu-[123]\.md$/.test(file.basename ?? '')) return;

  visit(tree, 'element', (node, _, parent) => {
    // Keep published fragment identifiers when distinguishing the series links from the article outline.
    const label = node.children[0];
    if (node.tagName === 'h3' && label?.type === 'text') {
      if (label.value.trim() === '목차') {
        node.properties.id = '목차';
        label.value = '시리즈 목차';
      } else if (label.value.trim() === 'Summery') {
        node.properties.id = 'summery';
        label.value = 'Summary';
      }
    }
    const { href, src } = node.properties;
    if (node.tagName === 'img' && typeof src === 'string' && !node.properties.alt) {
      node.properties.alt = maliImages[src.split('/').pop()?.split('.')[0] ?? ''] ?? '';
    }
    if (node.tagName !== 'a' || typeof href !== 'string') return;
    if (/^\/mali-gpu-[123]$/.test(href)) node.properties.href = '/ko' + href;
    if (href === 'http://community.arm.com/docs/DOC-8055') {
      node.properties.href = armPosts + 'using-ds-5-streamline-with-mali-on-google-nexus-10';
      node.children = [{ type: 'text', value: 'Using DS-5 Streamline with Mali on Google Nexus 10' }];
      return;
    }
    if (!href.startsWith('https://community.arm.com/graphics/b/blog/posts/')) return;

    // Part 3 used the following article as both the next link and the attribution.
    const reference = parent?.type === 'element' && parent.tagName === 'em';
    const slug =
      reference && file.basename === 'mali-gpu-3.md'
        ? 'the-mali-gpu-an-abstract-machine-part-3---the-midgard-shader-core'
        : href.split('/').pop();
    node.properties.href = armPosts + slug;
    if (reference) {
      node.children = [
        { type: 'text', value: 'Arm Community · The Mali GPU — An Abstract Machine, Part ' + file.stem?.slice(-1) },
      ];
    }
  });
};
