export const profileLinks = {
  metaIntelligence: 'https://metaintelligence.co.kr/',
  mvi: 'https://metaintelligence.co.kr/solutions/mvi/',
  minigame: 'https://metaintelligence.co.kr/minigame/',
  goodLock: 'https://terrace.goodlocklabs.com/progress/134',
  rainEffect: 'https://tympanus.net/codrops/2015/11/04/rain-water-effect-experiments/',
  weatherRaindrop: 'https://www.youtube.com/watch?v=TcCMN2SMfPQ&t=14s',
  paperPdf: 'https://pdfs.semanticscholar.org/7044/9fa8ded1375bb37fe5c25f1f13e0eb6ec802.pdf',
  mathSlides: 'https://www.slideshare.net/WoohyunKim16/3d-85975448',
  openMpSlides: 'https://www.slideshare.net/slideshow/openmp-for-beginners/85975692',
  crossBridge: 'https://www.youtube.com/watch?v=j9WeBjJaUlE&list=PLFvdltGhnoAOEi8856S_SpO5De_5REK_o',
  smartVoice: 'https://www.youtube.com/playlist?list=PLFvdltGhnoANUmPkSl9IVSECUSKcswDoK',
  friendlyFarm: 'https://www.youtube.com/playlist?list=PLFvdltGhnoAPDOS2YjjSNd1FlrL-JpJZt',
  // The creator allows this clip on YouTube only.
  wonderlandExternal: 'https://www.youtube.com/watch?v=ofM3ofy1fek',
};

export const wonderlandVideos = ['H25LeNEQTl8', '_sbea9T3yzc', 'mwvoi2LDb9I', 'yu2Zy00WKEA'].map((id) => ({
  src: `https://www.youtube.com/embed/${id}`,
  href: `https://www.youtube.com/watch?v=${id}`,
}));

export const shaderLinks = [
  { label: 'Shadertoy', href: 'https://www.shadertoy.com/results?query=artrointel' },
  { label: 'EdgeGlow', href: 'https://gl-transitions.com/transition/EdgeGlow' },
  {
    label: 'GLSL',
    href: 'https://github.com/gl-transitions/gl-transitions/blob/8d96d33bcfbb294293dda099f835f3ab8fa718d7/transitions/EdgeTransition.glsl',
  },
];

export const canvasLinks = [
  { label: 'GitHub', href: 'https://github.com/artrointel/CanvasOverGLView' },
  {
    label: 'COGSurfaceEngine.java',
    href: 'https://github.com/artrointel/CanvasOverGLView/blob/4dd993c4dbfcaa3997334c50fca58995b7e1e7fc/cog/src/main/java/com/artrointel/cog/api/COGSurfaceEngine.java',
  },
];
