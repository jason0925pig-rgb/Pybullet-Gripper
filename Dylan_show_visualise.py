
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_excel('table.xlsx')
count = 100

BOX_POS = np.array([0, 0, 0.025])

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

for i in range(count):
    currentRow = data.iloc[i, :]

    #ObjectID = data.loc[i, "id"]
    Position_X = data.loc[i, "x"]
    Position_Y = data.loc[i, "y"]
    Position_Z = data.loc[i, "z"]
    Pose_yaw = data.loc[i, "yaw"]
    Pose_roll = data.loc[i, "roll"]
    Pose_pitch = data.loc[i, "pitch"]
    label = data.loc[i, "label"]

    # Calculate direction toward the cube
    U = BOX_POS[0] - Position_X
    V = BOX_POS[1] - Position_Y
    W = BOX_POS[2] - Position_Z

    # Set arrow color according to label
    if label == 1:
        arrow_color = 'green'
    else:
        arrow_color = 'red'

    # Plot vector arrow only
    ax.quiver(Position_X, Position_Y, Position_Z,
              U, V, W,
              color=arrow_color,
              length=0.15,
              normalize=True)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Gripper Direction Visualization')

plt.show()
