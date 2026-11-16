import type { Post } from '~/types';

// Preserve the archived articles byte for byte; their series metadata lives here.
export const archivedPostSeries: Record<string, NonNullable<Post['series']>> = {
  'mali-gpu-1': { root: 'mali-gpu', order: 1, title: '프레임 파이프라이닝' },
  'mali-gpu-2': { root: 'mali-gpu', order: 2, title: '타일 기반 렌더링' },
  'mali-gpu-3': { root: 'mali-gpu', order: 3, title: 'Midgard 셰이더 코어' },
};
