import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---------- Transformation Matrix Functions ----------

def translation_matrix(tx, ty, tz):
    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ])

def scaling_matrix(sx, sy, sz):
    return np.array([
        [sx, 0,  0,  0],
        [0,  sy, 0,  0],
        [0,  0,  sz, 0],
        [0,  0,  0,  1]
    ])

def rotation_matrix_x(theta):
    rad = np.radians(theta)
    return np.array([
        [1, 0,           0,          0],
        [0, np.cos(rad), -np.sin(rad), 0],
        [0, np.sin(rad), np.cos(rad),  0],
        [0, 0,           0,          1]
    ])

def rotation_matrix_y(theta):
    rad = np.radians(theta)
    return np.array([
        [np.cos(rad),  0, np.sin(rad), 0],
        [0,            1, 0,           0],
        [-np.sin(rad), 0, np.cos(rad), 0],
        [0,            0, 0,           1]
    ])

def rotation_matrix_z(theta):
    rad = np.radians(theta)
    return np.array([
        [np.cos(rad), -np.sin(rad), 0, 0],
        [np.sin(rad), np.cos(rad),  0, 0],
        [0,           0,            1, 0],
        [0,           0,            0, 1]
    ])

def reflection_matrix_xy():
    return np.array([
        [1, 0,  0, 0],
        [0, 1,  0, 0],
        [0, 0, -1, 0],
        [0, 0,  0, 1]
    ])

def shearing_matrix(shxy=0, shxz=0, shyx=0, shyz=0, shzx=0, shzy=0):
    return np.array([
        [1, shxy, shxz, 0],
        [shyx, 1, shyz, 0],
        [shzx, shzy, 1, 0],
        [0, 0, 0, 1]
    ])

# ---------- Object and Transformation ----------

# Define a cube (unit cube, origin at (0,0,0))
cube = np.array([
    [0, 1, 1, 0, 0, 1, 1, 0],  # x
    [0, 0, 1, 1, 0, 0, 1, 1],  # y
    [0, 0, 0, 0, 1, 1, 1, 1],  # z
    [1, 1, 1, 1, 1, 1, 1, 1]   # homogeneous coordinate
])

# Define hybrid transformation (you can change these!)
T = translation_matrix(5, 3, 2)
S = scaling_matrix(2, 2, 2)
R = rotation_matrix_y(60)
Ref = reflection_matrix_xy()
Sh = shearing_matrix(shxy=0.5, shyz=0.7)

# Combine transformations
hybrid_matrix = T @ R @ S @ Ref @ Sh

# Apply transformation
transformed_cube = np.dot(hybrid_matrix, cube)

# ---------- Visualization ----------

def plot_cube(ax, vertices, color='skyblue', edge_color='black', label=''):
    # Convert 4D homogeneous coordinates to 3D
    x, y, z = vertices[:3]

    # Define the 12 cube edges using vertex indices
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7],  # top and bottom
        [0, 1, 5, 4], [2, 3, 7, 6],  # sides
        [1, 2, 6, 5], [4, 7, 3, 0]   # sides
    ]

    verts = [[list(zip(x[face], y[face], z[face]))] for face in faces]

    poly3d = [list(zip(x[face], y[face], z[face])) for face in faces]
    ax.add_collection3d(Poly3DCollection(poly3d, facecolors=color, edgecolors=edge_color, linewidths=1, alpha=0.5))

    # Label center
    cx, cy, cz = np.mean(x), np.mean(y), np.mean(z)
    ax.text(cx, cy, cz, label, color='red')

# Setup 3D plot
fig = plt.figure(figsize=(12, 6))

# Original cube
ax1 = fig.add_subplot(121, projection='3d')
plot_cube(ax1, cube, color='lightgreen', label='Original')
ax1.set_title("Original Cube")
ax1.set_xlim(-2, 4)
ax1.set_ylim(-2, 6)
ax1.set_zlim(-2, 6)

# Transformed cube
ax2 = fig.add_subplot(122, projection='3d')
plot_cube(ax2, transformed_cube, color='orange', label='Transformed')
ax2.set_title("Transformed Cube")
ax2.set_xlim(-2, 8)
ax2.set_ylim(-2, 8)
ax2.set_zlim(-2, 8)

plt.tight_layout()
plt.show()
