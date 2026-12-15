---
publishDate: 2020-02-28T20:32:20+03:00
title: 'Efficient blur rendering'
excerpt: 'How downscaling and the number of texture samples affect a two-pass Gaussian blur.'
author: 'Woohyun Kim'
category: 'Graphics'
tags:
  - 'Gaussian'
  - 'Blur'
  - 'Real-time'
  - 'Rendering'
language: en
translations:
  ko: 'efficient-blur-rendering-ko'
  en: 'efficient-blur-rendering'
---

Blur is common in games and movies, and it turns up in mobile interfaces too. It’s particularly easy to spot in Apple products.

Even on the GPU, blur can be an expensive post-processing effect. How can we bring that cost down enough to render it in real time?

## The blur passes

Let’s start with a familiar way of rendering a blur.

1. Take the texture to be blurred as input.
2. Apply a vertical blur and render into a smaller framebuffer, FBO1.
3. Read the color texture from FBO1, apply a horizontal blur, and render into FBO2 at the same reduced resolution.
4. Upscale the color texture from FBO2 to the original size.

The horizontal pass can come first, too. I use framebuffer objects here, but any render-to-texture setup will do.

<img src="/assets/img/blur-renderpass.png" alt="From left to right, the input texture, FBO1 after the first pass, and FBO2 after the second" width="558" height="197" />

The fragment shader is simple. It samples the center texel once, then takes pairs of samples at equal distances on either side along `uTexelOffset`.

```glsl
// Fragment shader
void main(void) {
    // ...
    vec4 blurColor = texture(sInputTexture, vUv) * uWeights[0];
    // The CPU sets uBlurRadius according to the downscaling ratio.
    for (int i = 1; i < uBlurRadius; ++i) {
        vec2 offset = uTexelOffset * float(i);
        blurColor += texture(sInputTexture, vUv + offset) * uWeights[i];
        blurColor += texture(sInputTexture, vUv - offset) * uWeights[i];
    }
    // ...
}
```

The second pass has to wait for the result of the first. So why do it this way?

- Scaling a texture down and back up is relatively cheap on the GPU.
- A Gaussian kernel can be separated into horizontal and vertical kernels.

Downscaling and upscaling alone produce some blur. A smaller framebuffer also means fewer fragments to shade.

## Blur radius and downscaling

As the blur radius grows, the shader has to sample more neighboring texels. But does the loop really have to grow with the input radius?

Downscaling already gives us some of the blur. Before adding more iterations, it’s worth seeing how far we can reduce the resolution. We can try a few ratios for different radii or work out the relationship between the downscaling ratio and the kernel function.

On an FHD screen, 4 to 32 texture samples in the fragment shader worked well for a range of radii with a Gaussian kernel. A larger input radius doesn’t always mean more samples. The count depends on the size of the kernel after downscaling.

I reduced the radius by the same factor as the texture and used the reduced radius to calculate $\sigma$ for the Gaussian kernel. In the example below, setting `maxIteration` to 32 limits the number of weights we store to 32.

The number of weights in `mWeights` gives us `uBlurRadius` for the shader above. With $n$ weights, the shader takes one sample at the center and $n-1$ on either side, for a total of $2n-1$ texture fetches per fragment in each pass.

```java
// CPU pseudocode. Both radius and maxIteration are positive.
void determineKernel(float radius, int maxIteration) {
    mDownscaleRatio = 1;
    while (radius > maxIteration) {
        mDownscaleRatio *= 2;
        radius *= 0.5f;
    }
    mGaussianRadius = radius;
    setGaussianKernel();
}

void setGaussianKernel() {
    final double s = mGaussianRadius / Math.sqrt(2.0 * Math.log(255.0));
    final double c1 = 1.0 / (Math.sqrt(2.0 * Math.PI) * s);
    final double c2 = -1.0 / (2.0 * s * s);

    int count = (int) Math.ceil(mGaussianRadius);
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        mWeights[i] = (float) (c1 * Math.exp(i * i * c2));
        sum += (i == 0 ? mWeights[i] : 2.0 * mWeights[i]);
    }
    for (int i = 0; i < count; ++i) {
        mWeights[i] /= sum;
    }
}
```

## Mipmapping the input texture

The first pass renders the input texture into a smaller buffer. To reduce aliasing during this pass, use trilinear filtering on the input texture.

Generate the mipmaps once the GPU has finished rendering the input texture, and set its `MIN_FILTER` to `LINEAR_MIPMAP_LINEAR`.

## Sampling with a weighted arithmetic mean

Specifying the radius in pixels makes it easy to tell how far the blur will reach. The shader above samples each texel in that range.

If we know the weights of two adjacent texels, we can take a single sample between them. The ratio of their weights tells us where to sample. Linear filtering gives us their weighted mean, which we multiply by the sum of the two weights. This can cut the number of iterations nearly in half. When skipping texels, check for aliasing.

## Screen edges

Near the edge of the screen, part of the kernel falls outside the texture. Setting the wrap mode to `MIRRORED_REPEAT` often takes care of the resulting artifacts.

## The trade-off between performance and quality

Without understanding this trade-off between performance and quality, you're not going to get a satisfactory solution.
