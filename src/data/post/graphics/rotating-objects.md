---
publishDate: 2019-04-28T13:32:20+03:00
title: 'Rotating objects in 3D Engines'
excerpt: 'Rotating an object with a mouse drag, orbiting the camera, and handling a change of view.'
author: 'Woohyun Kim'
category: 'Graphics'
tags:
  - 'Unity'
  - 'Unreal'
  - 'Rotation'
  - 'Mathematics'
language: en
translations:
  ko: 'rotating-objects-ko'
  en: 'rotating-objects'
---

We often need to rotate objects in a 3D engine. There are plenty of ways to do it. Here are a few, along with the math behind them.

## 1. Rotating an object with a mouse drag

Suppose we want to rotate an object in 3D by dragging the mouse across the screen. We know where the user pressed the mouse button and where the mouse is now. For the moment, let’s keep the camera’s transform matrix fixed.

<img src="/assets/projects/rotating-objects/rotating-objects.png" alt="Dragging a box from the lower left toward the upper right on the screen" width="634" height="361" />

The circle on the left is where the drag started. The one on the right is the mouse position in the current frame. In this example, we can assume the user wants to rotate the box up and to the right, by an amount that depends on the length of the drag.

We need to get an angle and an axis of rotation in 3D from those two points on the screen.

### The angle and axis of rotation

Let $P=(x,y)$ be the starting point and $P'=(x',y')$ the current position. The vector between them gives us the direction and length of the drag.

$$
M = P' - P
$$

For a nonzero drag, let’s use the length of $M$ as the angle. What about the axis?

Suppose the camera is at $(0,0,a)$, where $a>0$, looking at the origin. The camera looks along $(0,0,-a)$. Give $M$ a third component of zero so it lies in the plane of the screen. The cross product of the viewing direction and this vector gives us the axis of rotation.

<img src="/assets/projects/rotating-objects/rotating-objects-cross.png" alt="Screen and world coordinates with the drag direction in orange and the perpendicular axis of rotation in gray" width="622" height="490" />

Now we can make a quaternion from the angle and axis and use it to rotate the object. On the canvas, $+y$ points down, so I’ve reversed the sign of `dy`.

```java
@Override
public void onDown(MouseEvent e, Object o) {
    // Save the orientation at mouse-down.
    prevOrientation = o.get().getTransformData().getOrientation();
    prevX = e.x;
    prevY = e.y;
}

// Canvas coordinates increase to the right and down.
@Override
public void onDrag(MouseEvent e, Object o) {
    // Compute P' - P, then flip the y component.
    int dx = e.x - prevX;
    int dy = e.y - prevY;
    Vector3f delta = new Vector3f(dx, -dy, 0);

    // Angle
    float angle = delta.length();

    // (0, 0, -1) is the camera's viewing direction.
    Vector3f rotAxis = new Vector3f(0, 0, -1).cross(delta).normalize();

    // Apply a local rotation to the saved orientation.
    Quaternionf rotation = new Quaternionf(new AxisAngle4f(angle, rotAxis));
    Quaternionf newOrientation = new Quaternionf(prevOrientation).mul(rotation);

    // For a world-space rotation, use rotation * prevOrientation.
    o.get().getTransformData().setOrientation(newOrientation);
}
```

Try rotating an object about its local axes as in the code above. Once the object has rotated more than 180 degrees about one of the axes, it can get a little tricky to make it move the way you expect. The object has turned over, but the camera hasn’t moved.

Local rotation works well for a first-person camera, as in an FPS game. Here we’re looking at the object from the outside, as we would with a third-person camera. Let’s try moving the camera instead.

## 2. Orbital rotation of the camera

We can also change what we see on the screen by updating the camera’s view matrix on each drag event. Think of looking around the globe in Google Earth. It’s as if the camera were moving along the surface of a sphere while looking at its center.

We’ll be working in the camera’s local coordinate system, so the first thing we need is an orthogonal basis for the camera.

### The camera’s orthogonal basis

Given the camera’s position, we usually set up a look-at transform by specifying an up vector and a point to look at.

<img src="/assets/projects/rotating-objects/camera-lookat.png" alt="The camera’s up vector and its line of sight toward the object" width="398" height="417" />

The up vector, shown in red, tells us which way is up on the screen. The look direction tells us what we’ll see at the center of the screen.

Let $U$ and $L$ be perpendicular unit vectors in these two directions. The camera’s orthogonal basis $O$ is then

$$
\begin{aligned}
O.z &= -L \\
O.y &= U \\
O.x &= \operatorname{cross}(L,U)
\end{aligned}
$$

When we drag to the right, “right” means right as seen from the camera. So we need this basis to express the displacement on the screen in world coordinates. In the code below, `prevCameraBasis[0]` and `prevCameraBasis[1]` correspond to $O.x$ and $O.y$.

### Applying the rotation to the camera

As before, we can use the direction and length of the drag to find an axis and angle. This time we’ll apply the rotation to the camera.

<img src="/assets/projects/rotating-objects/camera-orbital-rotation.png" alt="The camera position and up vector rotating together around the object" width="594" height="394" />

The camera position and the up vector rotate together. The point the camera looks at stays fixed, so moving the camera also changes its look direction. Here the center of rotation is the origin.

```java
@Override
public void onDown(MouseEvent e, TransformCamera camera) {
    // Save the camera basis and transform at mouse-down.
    prevCameraBasis = camera.getOrthonormalBasisOrientationBase();
    prevCameraTransform = camera.getTransformData().getCurrentTransformMatrix();
    prevPosition = camera.getTransformData().getPosition3f();
    prevX = e.x;
    prevY = e.y;
}

@Override
public void onDrag(MouseEvent e, TransformCamera camera) {
    Point delta = new Point(e.x - prevX, -(e.y - prevY));

    // Express the drag in world space using the camera basis.
    Vector3f dx = new Vector3f(prevCameraBasis[0]).mul(delta.x);
    Vector3f dy = new Vector3f(prevCameraBasis[1]).mul(delta.y);
    Vector3f direction = new Vector3f(dx).add(dy);

    // Find the rotation angle and axis as before.
    float angle = direction.length();
    Vector3f rotAxis = new Vector3f(direction).cross(prevPosition).normalize();
    Quaternionf rotation = new Quaternionf(new AxisAngle4f(angle, rotAxis)).normalize();

    // Rotate the camera about the origin.
    Matrix4f transform = TransformData.getOrbitalRotationLookup(prevCameraTransform, zero, rotation);
    camera.setTransformData(transform);
}

// TransformData#getOrbitalRotationLookup
public static Matrix4f getOrbitalRotationLookup(Matrix4f xForm, Vector3f center, Quaternionf rotation) {
    // Get the position and up vector from the camera transform.
    TransformData data = new TransformData(xForm);
    Vector3f newPosition = data.getPosition3f();
    Vector4f up = new Vector4f();
    data.getCurrentTransformMatrix().getColumn(1, up);
    Vector3f newUpVector = new Vector3f(up.x, up.y, up.z);

    // Rotate the camera position and up vector.
    newPosition = rotation.transform(newPosition.sub(center));
    newUpVector = rotation.transform(newUpVector);

    // Keep the camera pointed at the center.
    Matrix4f ret = new Matrix4f();
    ret.setLookAt(newPosition, center, newUpVector);
    ret.invert(); // From view matrix to camera transform
    return ret;
}
```

Let’s go back to the first example. Can we still rotate the object the same way after the camera has moved?

## 3. Rotating an object after moving the camera

In the first example, we fixed the camera on the $z$-axis. The horizontal and vertical directions on the screen lined up with the $x$- and $y$-axes of the world coordinate system (WCS). We could use the rotation axis we found on the screen directly.

After we move the camera, the axes of the camera coordinate system (CCS) may no longer line up with those of the WCS. For the same drag on the screen, we now have to transform the rotation axis to account for the camera’s orientation.

Let $o$ be the orientation of the object and $R$ the result of rotating it. The order of multiplication depends on the coordinate system.

1. For a rotation $x_w$ in the WCS, $R = x_w \cdot o$.
2. For a rotation $x_l$ in the local coordinate system (LCS), $R = o \cdot x_l$.

Replace $o$ with the camera’s view matrix $v$ and multiply it on the left by the rotation $x_w$ from the first example. What rotation $x_l$ would we have to apply on the right to get the same result?

$$
R = x_w \cdot v = v \cdot x_l
$$

Multiplying both sides on the left by $v^{-1}$ gives us

$$
x_l = v^{-1} \cdot x_w \cdot v
$$

Since we’re using the camera as our reference, let’s call this rotation $x_v$.

$$
x_v = v^{-1} \cdot x_w \cdot v
$$

In the first formula, we can now replace $x_w$ with $x_v$ to get $R = x_v \cdot o$. We could also use a local rotation here if needed. The object in this example is a cube map.

```java
// Rotate a cube map with the same drag gesture as in the first example.
@Override
public void onDown(MouseEvent e, GLPreview preview) {
    prevOrientation = TypeConverter.FloatArrayToQuaternionf(preview.getCubemap());
    prevX = e.x;
    prevY = e.y;
}

@Override
public void onDrag(MouseEvent e, GLPreview preview) {
    int dx = e.x - prevX;
    int dy = e.y - prevY;
    Vector3f delta = new Vector3f(dx, -dy, 0);

    float angle = delta.length() / CAM_SENSITIVITY;
    Vector3f rotAxis = new Vector3f(0, 0, -1).cross(delta).normalize();
    Matrix4f rotationMat = new Matrix4f().set(new AxisAngle4f(angle, rotAxis));

    // Convert the drag rotation using the view matrix.
    Matrix4f viewMatrix = new Matrix4f().set(mCamera.getViewMatrix());
    Matrix4f viewMatrixInv = new Matrix4f(viewMatrix).invert();
    rotationMat = viewMatrixInv.mul(rotationMat).mul(viewMatrix); // x_v
    Quaternionf rotationCameraBased = new Quaternionf();
    rotationMat.getUnnormalizedRotation(rotationCameraBased);

    Quaternionf newOrientation = rotationCameraBased.mul(new Quaternionf(prevOrientation)); // x_v * o
    mPreviewCanvas.setCubemap(TypeConverter.quaternionfToFloatArray(newOrientation));
    if(!mPreviewCanvas.isDisposed()) {
        mPreviewCanvas.redraw();
    }
}
```

We can now rotate the object with a mouse drag from any camera position, just as we could with the orbital camera.
