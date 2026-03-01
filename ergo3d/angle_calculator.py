import numpy as np

class AngleCalculator:

    def angle_between(self, v1, v2):
        v1 = np.array(v1)
        v2 = np.array(v2)
        dot   = np.dot(v1, v2)
        norms = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norms == 0:
            return 0.0
        cos_angle = np.clip(dot / norms, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    def trunk_flexion(self, joints):
        l_shoulder   = joints['left_shoulder']
        r_shoulder   = joints['right_shoulder']
        l_hip        = joints['left_hip']
        r_hip        = joints['right_hip']
        shoulder_mid = (l_shoulder + r_shoulder) / 2
        hip_mid      = (l_hip + r_hip) / 2
        spine_vector = shoulder_mid - hip_mid
        vertical     = np.array([0, -1, 0])
        return round(self.angle_between(spine_vector, vertical), 2)

    def trunk_lateral_bend(self, joints):
        l_shoulder   = joints['left_shoulder']
        r_shoulder   = joints['right_shoulder']
        l_hip        = joints['left_hip']
        r_hip        = joints['right_hip']
        shoulder_vec = r_shoulder - l_shoulder
        hip_vec      = r_hip - l_hip
        s2d = np.array([shoulder_vec[0], shoulder_vec[1]])
        h2d = np.array([hip_vec[0],      hip_vec[1]])
        return round(self.angle_between(s2d, h2d), 2)

    def trunk_rotation(self, joints):
        l_shoulder   = joints['left_shoulder']
        r_shoulder   = joints['right_shoulder']
        l_hip        = joints['left_hip']
        r_hip        = joints['right_hip']
        shoulder_vec = r_shoulder - l_shoulder
        hip_vec      = r_hip - l_hip
        sxz = np.array([shoulder_vec[0], shoulder_vec[2]])
        hxz = np.array([hip_vec[0],      hip_vec[2]])
        return round(self.angle_between(sxz, hxz), 2)

    def neck_flexion(self, joints):
        l_shoulder   = joints['left_shoulder']
        r_shoulder   = joints['right_shoulder']
        shoulder_mid = (l_shoulder + r_shoulder) / 2
        nose         = joints['nose']
        l_hip        = joints['left_hip']
        r_hip        = joints['right_hip']
        hip_mid      = (l_hip + r_hip) / 2
        neck_vec     = nose - shoulder_mid
        spine_vec    = shoulder_mid - hip_mid
        return round(self.angle_between(neck_vec, spine_vec), 2)

    def upper_arm_elevation(self, joints, side='right'):
        if side == 'right':
            shoulder = joints['right_shoulder']
            elbow    = joints['right_elbow']
            hip      = joints['right_hip']
        else:
            shoulder = joints['left_shoulder']
            elbow    = joints['left_elbow']
            hip      = joints['left_hip']
        upper_arm    = elbow - shoulder
        trunk_vector = shoulder - hip
        return round(self.angle_between(upper_arm, trunk_vector), 2)

    def lower_arm_angle(self, joints, side='right'):
        if side == 'right':
            shoulder = joints['right_shoulder']
            elbow    = joints['right_elbow']
            wrist    = joints['right_wrist']
        else:
            shoulder = joints['left_shoulder']
            elbow    = joints['left_elbow']
            wrist    = joints['left_wrist']
        upper_arm = shoulder - elbow
        forearm   = wrist - elbow
        return round(self.angle_between(upper_arm, forearm), 2)

    def compute_all(self, joints):
        return {
            'trunk_flexion':       self.trunk_flexion(joints),
            'trunk_lateral_bend':  self.trunk_lateral_bend(joints),
            'trunk_rotation':      self.trunk_rotation(joints),
            'neck_flexion':        self.neck_flexion(joints),
            'right_arm_elevation': self.upper_arm_elevation(joints, side='right'),
            'left_arm_elevation':  self.upper_arm_elevation(joints, side='left'),
            'right_elbow_angle':   self.lower_arm_angle(joints, side='right'),
            'left_elbow_angle':    self.lower_arm_angle(joints, side='left'),
        }