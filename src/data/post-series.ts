import type { Post } from '~/types';

// Preserve the archived articles byte for byte; their series metadata lives here.
export const archivedPostSeries: Record<string, NonNullable<Post['series']>> = {
  'mali-gpu-1': { root: 'mali-gpu', order: 1, title: 'Frame Pipelining' },
  'mali-gpu-2': { root: 'mali-gpu', order: 2, title: 'Tile-based Rendering' },
  'mali-gpu-3': { root: 'mali-gpu', order: 3, title: 'The Midgard Shader Core' },
};
