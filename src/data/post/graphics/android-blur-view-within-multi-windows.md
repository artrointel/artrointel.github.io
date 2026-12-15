---
publishDate: 2020-03-03T13:32:20+03:00
title: 'Android View blur with windows'
excerpt: 'How can a View on Android P use a blurred image of the windows behind it?'
author: 'Woohyun Kim'
category: 'Android'
tags:
  - 'Android'
  - 'View'
  - 'Gaussian'
  - 'Blur'
  - 'Window'
  - 'Runtime'
language: en
translations:
  ko: 'android-blur-view-within-multi-windows-ko'
  en: 'android-blur-view-within-multi-windows'
---

The blur effects below were common on Windows, iOS and Ubuntu. They were hard to find on Android P.

|                                     Windows                                     |                                 iOS                                  |                                    Ubuntu                                     |
| :-----------------------------------------------------------------------------: | :------------------------------------------------------------------: | :---------------------------------------------------------------------------: |
| [![Blur in Windows 10](/assets/img/blur-win10.png)](/assets/img/blur-win10.png) | [![Blur in iOS](/assets/img/blur-ios.png)](/assets/img/blur-ios.png) | [![Blur in Ubuntu](/assets/img/blur-ubuntu.png)](/assets/img/blur-ubuntu.png) |

Blur can make an interface look more appealing. It can also make the content harder to read. The blur radius, the way the layers blend, and the color and amount of dimming all affect the result.

Each of these systems draws the screen a little differently, but they all use windows and views.

## Windows and views

### Independent windows

Several windows can overlap on screen. A system process called the compositor combines them in stacking order.

Different processes can draw different windows. One process can’t freely read the contents of another process’s window. For example, an arbitrary process shouldn’t be able to capture the screen of a banking app.

### Views within a window

A window can contain a hierarchy of views. A render thread in the window’s process draws these views into a buffer. The contents of that buffer are what we see in the window.

No window needs to know anything about another window’s view hierarchy.

## What’s behind the buttons in iOS?

Look at the background of the buttons in these two examples.

|                                      iOS wallpaper settings                                       |                                                  Safari                                                   |
| :-----------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------: |
| [![Wallpaper options over a photo](/assets/img/blur-ios-view.png)](/assets/img/blur-ios-view.png) | [![Request Desktop Site over a web page](/assets/img/blur-ios-view2.png)](/assets/img/blur-ios-view2.png) |

Suppose one process draws the window containing the buttons and another draws the window underneath. The process drawing the buttons can’t read the contents of the window behind it. Yet each button shows a blurred image of just the area behind it.

How could we do that?

## Rendering on Android

On Android, the app draws the views in a window using `RenderThread`. A system process called `SurfaceFlinger` coordinates the composition of the windows with VSync.

<img src="/assets/img/android-graphics-pipeline.png" alt="Buffers passing from each process through BufferQueue to SurfaceFlinger and Hardware Composer" width="601" height="334" />

Each process draws its views and submits the result to SurfaceFlinger through a Surface. SurfaceFlinger composes the windows in stacking order, and the result goes to the display driver.

## Using the windows behind a View

From inside one window we can’t get the rendered contents of the windows behind it. The compositor, however, processes the windows in z-order. That gives us a point at which we can blur the windows underneath.

The compositor needs a way to render the blur. Android’s composition engine isn’t fully abstracted, but we can extend it to support blur.

### Sharing the blurred buffer

Suppose an app needs a blurred background for a View. It could ask the compositor to “blur the windows behind mine.”

At composition time, the compositor renders the blur from the windows behind the requesting window. Now it needs to pass the result back to the app.

The system can share the buffer without copying it. The app gets access to the buffer through a file descriptor, and `RenderThread` can use it as the background texture for the View.

## One frame of latency

There’s a timing issue here. **When can the app use the result?**

<img src="/assets/img/android-graphics-pipeline-n-1.png" alt="The app requests a blur in frame 56 and acquires the result in frame 57" width="625" height="290" />

If the app requests a blur while drawing frame $N-1$, SurfaceFlinger renders the blur when it composes that frame. The app can use the result on its next draw call, in frame $N$. In the diagram, the app requests the blur in frame 56 and uses it in frame 57.

I think one frame of latency is acceptable here. The difference between two consecutive blurred backgrounds is hard to see, and most users are unlikely to notice the delay itself.

You can see the same effect on other platforms. On Windows 10, try pressing `Print Screen` while opening or closing the Action Center.

---

When I implemented this on Android P, the result looked much like it did on the other platforms. The extra rendering also increased power consumption.

That leaves a trade-off between power consumption and the visual effect.
