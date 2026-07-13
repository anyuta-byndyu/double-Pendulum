import pybullet
import time
import pybullet_data

physicsClient=pybullet.connect(pybullet.GUI)
pybullet.setAdditionalSearchPath(pybullet_data.getDataPath())
planeID=pybullet.loadURDF('plane.urdf')

robot=pybullet.loadURDF('double_pendulum.urdf')


while pybullet.isConnected():
    pybullet.stepSimulation()
    time.sleep(1. / 240.)