import numpy as np

class REBAScorer:

    def score_neck(self, neck_flexion, lateral_bend, rotation):
        score = 1 if neck_flexion <= 20 else 2
        if lateral_bend > 10 or rotation > 10:
            score += 1
        return score

    def score_trunk(self, trunk_flexion, lateral_bend, rotation):
        if trunk_flexion <= 5:
            score = 1
        elif trunk_flexion <= 20:
            score = 2
        elif trunk_flexion <= 60:
            score = 3
        else:
            score = 4
        if lateral_bend > 10 or rotation > 10:
            score += 1
        return score

    def score_legs(self, joints):
        l_ankle = joints.get('left_ankle')
        r_ankle = joints.get('right_ankle')
        l_knee  = joints.get('left_knee')
        l_hip   = joints.get('left_hip')

        if l_ankle is None or r_ankle is None:
            return 1

        if abs(l_ankle[0] - r_ankle[0]) > 0.3:
            return 2

        if l_knee is not None and l_hip is not None:
            thigh = l_knee - l_hip
            shin  = l_ankle - l_knee
            dot   = np.dot(thigh, shin)
            norms = np.linalg.norm(thigh) * np.linalg.norm(shin)
            if norms > 0:
                knee_angle = np.degrees(np.arccos(np.clip(dot/norms, -1, 1)))
                if knee_angle > 30:
                    return 2
        return 1

    def score_upper_arm(self, arm_elevation, shoulder_raised=False):
        if arm_elevation <= 20:
            score = 1
        elif arm_elevation <= 45:
            score = 2
        elif arm_elevation <= 90:
            score = 3
        else:
            score = 4
        if shoulder_raised:
            score += 1
        return score

    def score_lower_arm(self, elbow_angle):
        return 1 if 60 <= elbow_angle <= 100 else 2

    def score_wrist(self, wrist_angle=15, twisted=False):
        score = 1 if wrist_angle <= 15 else 2
        if twisted:
            score += 1
        return score

    def table_a(self, neck, trunk, legs):
        table = {
            (1,1,1):1,(1,1,2):2,(1,2,1):2,(1,2,2):3,(1,3,1):3,(1,3,2):3,
            (2,1,1):2,(2,1,2):3,(2,2,1):3,(2,2,2):4,(2,3,1):4,(2,3,2):5,
            (3,1,1):3,(3,1,2):4,(3,2,1):4,(3,2,2):5,(3,3,1):5,(3,3,2):6,
            (4,1,1):4,(4,1,2):5,(4,2,1):5,(4,2,2):6,(4,3,1):6,(4,3,2):7,
            (5,1,1):6,(5,1,2):7,(5,2,1):7,(5,2,2):8,(5,3,1):8,(5,3,2):9,
        }
        trunk = min(max(trunk, 1), 5)
        neck  = min(max(neck,  1), 3)
        legs  = min(max(legs,  1), 2)
        return table.get((trunk, neck, legs), 9)

    def table_b(self, upper_arm, lower_arm, wrist):
        table = {
            (1,1,1):1,(1,1,2):2,(1,2,1):1,(1,2,2):2,
            (2,1,1):1,(2,1,2):3,(2,2,1):2,(2,2,2):3,
            (3,1,1):2,(3,1,2):4,(3,2,1):3,(3,2,2):5,
            (4,1,1):3,(4,1,2):5,(4,2,1):4,(4,2,2):6,
            (5,1,1):4,(5,1,2):6,(5,2,1):5,(5,2,2):7,
            (6,1,1):5,(6,1,2):7,(6,2,1):6,(6,2,2):8,
        }
        upper_arm = min(max(upper_arm, 1), 6)
        lower_arm = min(max(lower_arm, 1), 2)
        wrist     = min(max(wrist,     1), 2)
        return table.get((upper_arm, lower_arm, wrist), 8)

    def table_c(self, score_a, score_b):
        table = {
            (1,1):1,  (1,2):1,  (1,3):2,  (1,4):3,  (1,5):4,  (1,6):6,
            (2,1):1,  (2,2):2,  (2,3):3,  (2,4):4,  (2,5):5,  (2,6):6,
            (3,1):2,  (3,2):3,  (3,3):3,  (3,4):4,  (3,5):5,  (3,6):7,
            (4,1):3,  (4,2):4,  (4,3):4,  (4,4):5,  (4,5):6,  (4,6):8,
            (5,1):4,  (5,2):4,  (5,3):4,  (5,4):6,  (5,5):7,  (5,6):8,
            (6,1):6,  (6,2):6,  (6,3):6,  (6,4):7,  (6,5):8,  (6,6):9,
            (7,1):7,  (7,2):7,  (7,3):7,  (7,4):8,  (7,5):9,  (7,6):9,
            (8,1):8,  (8,2):8,  (8,3):8,  (8,4):9,  (8,5):10, (8,6):10,
            (9,1):9,  (9,2):9,  (9,3):9,  (9,4):10, (9,5):10, (9,6):11,
            (10,1):10,(10,2):10,(10,3):10,(10,4):11,(10,5):11,(10,6):12,
            (11,1):11,(11,2):11,(11,3):11,(11,4):11,(11,5):12,(11,6):12,
            (12,1):12,(12,2):12,(12,3):12,(12,4):12,(12,5):12,(12,6):12,
        }
        score_a = min(max(score_a, 1), 12)
        score_b = min(max(score_b, 1), 6)
        return table.get((score_a, score_b), 12)

    def risk_level(self, final_score):
        if final_score == 1:
            return "Negligible", (0, 255, 0)
        elif final_score <= 3:
            return "Low",        (0, 255, 0)
        elif final_score <= 7:
            return "Medium",     (0, 165, 255)
        elif final_score <= 10:
            return "High",       (0, 0, 255)
        else:
            return "Very High",  (0, 0, 139)

    def compute(self, angles, joints, activity_score=0):
        neck_s  = self.score_neck(
                    angles['neck_flexion'],
                    angles['trunk_lateral_bend'],
                    angles['trunk_rotation'])
        trunk_s = self.score_trunk(
                    angles['trunk_flexion'],
                    angles['trunk_lateral_bend'],
                    angles['trunk_rotation'])
        legs_s  = self.score_legs(joints)
        score_a = self.table_a(neck_s, trunk_s, legs_s)

        upper_s = max(self.score_upper_arm(angles['right_arm_elevation']),
                      self.score_upper_arm(angles['left_arm_elevation']))
        lower_s = max(self.score_lower_arm(angles['right_elbow_angle']),
                      self.score_lower_arm(angles['left_elbow_angle']))
        wrist_s = self.score_wrist()
        score_b = self.table_b(upper_s, lower_s, wrist_s)

        final        = self.table_c(score_a, score_b) + activity_score
        level, color = self.risk_level(final)

        return {
            'neck_score':  neck_s,
            'trunk_score': trunk_s,
            'legs_score':  legs_s,
            'score_a':     score_a,
            'upper_arm':   upper_s,
            'lower_arm':   lower_s,
            'wrist':       wrist_s,
            'score_b':     score_b,
            'final_score': final,
            'risk_level':  level,
            'risk_color':  color
        }