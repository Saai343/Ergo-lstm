import numpy as np

class RULAScorer:

    def score_upper_arm(self, elevation, shoulder_raised=False, abducted=False):
        if elevation <= 20:
            score = 1
        elif elevation <= 45:
            score = 2
        elif elevation <= 90:
            score = 3
        else:
            score = 4
        if shoulder_raised:
            score += 1
        if abducted:
            score += 1
        return score

    def score_lower_arm(self, elbow_angle):
        return 1 if 60 <= elbow_angle <= 100 else 2

    def score_wrist(self, wrist_angle=10, twisted=False):
        score = 1 if wrist_angle <= 15 else 2
        if twisted:
            score += 1
        return score

    def score_wrist_twist(self, twisted=False):
        return 2 if twisted else 1

    def score_neck(self, neck_flexion, lateral_bend=0, rotation=0):
        if neck_flexion <= 10:
            score = 1
        elif neck_flexion <= 20:
            score = 2
        else:
            score = 3
        if lateral_bend > 10:
            score += 1
        if rotation > 10:
            score += 1
        return score

    def score_trunk(self, trunk_flexion, lateral_bend=0, rotation=0):
        if trunk_flexion <= 10:
            score = 1
        elif trunk_flexion <= 20:
            score = 2
        elif trunk_flexion <= 60:
            score = 3
        else:
            score = 4
        if lateral_bend > 10:
            score += 1
        if rotation > 10:
            score += 1
        return score

    def score_legs(self, joints):
        l_ankle = joints.get('left_ankle')
        r_ankle = joints.get('right_ankle')
        if l_ankle is None or r_ankle is None:
            return 1
        return 2 if abs(l_ankle[0] - r_ankle[0]) > 0.3 else 1

    def table_a(self, upper_arm, lower_arm, wrist, wrist_twist):
        table = {
            (1,1,1,1):1,(1,1,1,2):2,(1,1,2,1):2,(1,1,2,2):2,(1,1,3,1):2,(1,1,3,2):3,(1,1,4,1):3,(1,1,4,2):3,
            (1,2,1,1):2,(1,2,1,2):2,(1,2,2,1):2,(1,2,2,2):2,(1,2,3,1):3,(1,2,3,2):3,(1,2,4,1):3,(1,2,4,2):3,
            (2,1,1,1):2,(2,1,1,2):2,(2,1,2,1):2,(2,1,2,2):3,(2,1,3,1):3,(2,1,3,2):3,(2,1,4,1):3,(2,1,4,2):4,
            (2,2,1,1):2,(2,2,1,2):2,(2,2,2,1):2,(2,2,2,2):3,(2,2,3,1):3,(2,2,3,2):3,(2,2,4,1):3,(2,2,4,2):4,
            (3,1,1,1):2,(3,1,1,2):3,(3,1,2,1):3,(3,1,2,2):3,(3,1,3,1):3,(3,1,3,2):4,(3,1,4,1):4,(3,1,4,2):5,
            (3,2,1,1):2,(3,2,1,2):3,(3,2,2,1):3,(3,2,2,2):3,(3,2,3,1):4,(3,2,3,2):4,(3,2,4,1):4,(3,2,4,2):5,
            (4,1,1,1):3,(4,1,1,2):3,(4,1,2,1):3,(4,1,2,2):4,(4,1,3,1):4,(4,1,3,2):4,(4,1,4,1):5,(4,1,4,2):5,
            (4,2,1,1):3,(4,2,1,2):3,(4,2,2,1):3,(4,2,2,2):4,(4,2,3,1):4,(4,2,3,2):4,(4,2,4,1):5,(4,2,4,2):5,
            (5,1,1,1):4,(5,1,1,2):4,(5,1,2,1):4,(5,1,2,2):4,(5,1,3,1):4,(5,1,3,2):5,(5,1,4,1):5,(5,1,4,2):6,
            (5,2,1,1):4,(5,2,1,2):4,(5,2,2,1):4,(5,2,2,2):4,(5,2,3,1):4,(5,2,3,2):5,(5,2,4,1):5,(5,2,4,2):6,
            (6,1,1,1):5,(6,1,1,2):5,(6,1,2,1):5,(6,1,2,2):6,(6,1,3,1):6,(6,1,3,2):7,(6,1,4,1):7,(6,1,4,2):7,
            (6,2,1,1):5,(6,2,1,2):5,(6,2,2,1):6,(6,2,2,2):6,(6,2,3,1):6,(6,2,3,2):7,(6,2,4,1):7,(6,2,4,2):7,
        }
        upper_arm  = min(max(upper_arm,   1), 6)
        lower_arm  = min(max(lower_arm,   1), 2)
        wrist      = min(max(wrist,       1), 4)
        wrist_twist= min(max(wrist_twist, 1), 2)
        return table.get((upper_arm, lower_arm, wrist, wrist_twist), 7)

    def table_b(self, neck, trunk, legs):
        table = {
            (1,1,1):1,(1,1,2):2,(1,2,1):2,(1,2,2):3,(1,3,1):2,(1,3,2):3,(1,4,1):3,(1,4,2):4,(1,5,1):4,(1,5,2):5,(1,6,1):5,(1,6,2):6,
            (2,1,1):1,(2,1,2):2,(2,2,1):2,(2,2,2):3,(2,3,1):2,(2,3,2):3,(2,4,1):3,(2,4,2):4,(2,5,1):4,(2,5,2):5,(2,6,1):5,(2,6,2):6,
            (3,1,1):1,(3,1,2):2,(3,2,1):2,(3,2,2):3,(3,3,1):3,(3,3,2):4,(3,4,1):4,(3,4,2):5,(3,5,1):5,(3,5,2):6,(3,6,1):6,(3,6,2):7,
            (4,1,1):2,(4,1,2):3,(4,2,1):3,(4,2,2):4,(4,3,1):4,(4,3,2):5,(4,4,1):5,(4,4,2):6,(4,5,1):6,(4,5,2):7,(4,6,1):7,(4,6,2):7,
            (5,1,1):3,(5,1,2):3,(5,2,1):3,(5,2,2):4,(5,3,1):4,(5,3,2):5,(5,4,1):5,(5,4,2):6,(5,5,1):6,(5,5,2):7,(5,6,1):7,(5,6,2):7,
            (6,1,1):4,(6,1,2):4,(6,2,1):4,(6,2,2):5,(6,3,1):5,(6,3,2):6,(6,4,1):6,(6,4,2):7,(6,5,1):7,(6,5,2):7,(6,6,1):7,(6,6,2):8,
        }
        neck  = min(max(neck,  1), 6)
        trunk = min(max(trunk, 1), 6)
        legs  = min(max(legs,  1), 2)
        return table.get((neck, trunk, legs), 8)

    def table_c(self, score_a, score_b):
        table = {
            (1,1):1,(1,2):2,(1,3):3,(1,4):3,(1,5):4,(1,6):5,(1,7):5,
            (2,1):2,(2,2):2,(2,3):3,(2,4):4,(2,5):4,(2,6):5,(2,7):5,
            (3,1):3,(3,2):3,(3,3):3,(3,4):4,(3,5):4,(3,6):5,(3,7):6,
            (4,1):3,(4,2):3,(4,3):3,(4,4):4,(4,5):5,(4,6):6,(4,7):6,
            (5,1):4,(5,2):4,(5,3):4,(5,4):5,(5,5):6,(5,6):7,(5,7):7,
            (6,1):4,(6,2):4,(6,3):5,(6,4):6,(6,5):6,(6,6):7,(6,7):7,
            (7,1):5,(7,2):5,(7,3):6,(7,4):7,(7,5):7,(7,6):7,(7,7):7,
            (8,1):5,(8,2):5,(8,3):6,(8,4):7,(8,5):7,(8,6):7,(8,7):7,
        }
        score_a = min(max(score_a, 1), 8)
        score_b = min(max(score_b, 1), 7)
        return table.get((score_a, score_b), 7)

    def risk_level(self, final_score):
        if final_score <= 2:
            return "Acceptable", (0, 255, 0)
        elif final_score <= 4:
            return "Low",        (0, 255, 0)
        elif final_score <= 6:
            return "Medium",     (0, 165, 255)
        elif final_score == 7:
            return "High",       (0, 0, 255)
        else:
            return "Very High",  (0, 0, 139)

    def compute(self, angles, joints, muscle_use=0, force_load=0):
        upper_s = max(self.score_upper_arm(angles['right_arm_elevation']),
                      self.score_upper_arm(angles['left_arm_elevation']))
        lower_s = max(self.score_lower_arm(angles['right_elbow_angle']),
                      self.score_lower_arm(angles['left_elbow_angle']))
        wrist_s       = self.score_wrist()
        wrist_twist_s = self.score_wrist_twist()
        score_a       = self.table_a(upper_s, lower_s, wrist_s, wrist_twist_s)
        score_a      += muscle_use + force_load

        neck_s  = self.score_neck(
                    angles['neck_flexion'],
                    angles['trunk_lateral_bend'],
                    angles['trunk_rotation'])
        trunk_s = self.score_trunk(
                    angles['trunk_flexion'],
                    angles['trunk_lateral_bend'],
                    angles['trunk_rotation'])
        legs_s  = self.score_legs(joints)
        score_b = self.table_b(neck_s, trunk_s, legs_s)
        score_b += muscle_use + force_load

        final        = self.table_c(score_a, score_b)
        level, color = self.risk_level(final)

        return {
            'upper_arm':   upper_s,
            'lower_arm':   lower_s,
            'wrist':       wrist_s,
            'score_a':     score_a,
            'neck_score':  neck_s,
            'trunk_score': trunk_s,
            'legs_score':  legs_s,
            'score_b':     score_b,
            'final_score': final,
            'risk_level':  level,
            'risk_color':  color
        }