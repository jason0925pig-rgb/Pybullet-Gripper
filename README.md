# GraspLab

### COMP0213 — Object-Oriented Programming for Robotics and AI

GraspLab is a robotic grasping simulation and machine learning application developed as part of the COMP0213 coursework at University College London (UCL).

The project explores how robotic grasping can be simulated and predicted using Python. By combining PyBullet simulation with machine learning, GraspLab allows users to generate grasp attempts, collect experimental data and predict whether a grasp is likely to succeed.

## Project Overview

Robotic grasping allows robots to interact with and manipulate objects in their environment. However, finding a stable grasp is not always straightforward, as the outcome can depend on the position and orientation of the gripper and the object being grasped.

GraspLab approaches this problem by generating different grasp configurations for objects such as cubes, cylinders and spheres. Each attempt is tested in PyBullet, where the gripper approaches the object, attempts to grasp it and performs a lifting test.

The resulting data can then be used to train machine learning models to predict the success or failure of new grasp configurations.

## Graphical User Interface

The graphical user interface was developed using PyQt6 and Qt Designer, allowing users to access the main features without running separate Python scripts.

After logging in or creating an account, users can navigate between the Dashboard, Simulation, Dataset, Machine Learning, Reports and Q&A pages.

The interface allows users to run grasp simulations, review collected data, train and test machine learning models, and view experimental results.

## Software Architecture

GraspLab follows the Model-View-Controller (MVC) architectural pattern, separating the graphical interface from simulation, machine learning and data management.

This structure allows different components to be developed, tested and maintained independently.

## Technologies Used

The project was developed in Python using PyBullet for robotic simulation, PyQt6 for the graphical interface, scikit-learn for machine learning, and pandas and NumPy for data processing.

SQLite is used for local data storage, while Supabase supports cloud-based data synchronisation.

## Installation

Download or clone the repository from GitHub and open the project folder in VS Code or another Python development environment.

Install the required dependencies using:

`pip install -r requirements.txt`

## Running GraspLab

To launch the graphical interface, run the following command from the project directory:

`python -m src.main --GUI`

The application will open the login window, where users can sign in or register an account. After logging in, the main application window will appear, providing access to the simulation, dataset and machine learning features.

## Division of Labor

Jason: Robot Arm(Bonus) + Controller + Supabase(SQL)(Bonus)
Jenny: View
Summer: Machine Learning in Model
Dylan: Simulation in Model