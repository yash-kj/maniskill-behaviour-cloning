import numpy as np

def get_pick_cube_metric_schema():
    return {"Cube Not Grasped | TCP moved towards Cube" : 0,
     "Cube Not Grasped | TCP didn't move to Cube" : 0,
     "Cube Grasped | Cube moved towards Goal Pos" : 0,
     "Cube Grasped | Cube NOT moved towards Goal Pos" : 0,
     "Cube Grasped | Cube moved towards Goal Pos | Cube Slipped" : 0,
     "Cube Grasped | Cube NOT moved towards Goal Pos | Cube Slipped" : 0}

def get_peg_insertion_metric_schema():
    return {"Peg Not Picked | TCP moved to Peg" : 0,
        "Peg Not Picked | TCP Did NOT Move to Peg" : 0,
        "Peg Picked | Peg Moved To Hole | Insertion Attempted" : 0,
        "Peg Picked | Peg Moved To Hole | Insertion Not Attempted" : 0,
        "Peg Picked | Peg Didn't Move To Hole" : 0,
        "Peg Picked | Peg Moved To Hole | Insertion Attempted | Peg Dropped" : 0,
        "Peg Picked | Peg Moved To Hole | Insertion Not Attempted | Peg Dropped" : 0,
        "Peg Picked | Peg Didn't Move To Hole | Peg Dropped" : 0}

def peg_insertion_failure_bucketing(obs_list : list):
    tcp_to_peg_distances = []
    peg_to_hole_distances = []
    peg_z_coord = []
    
    for obs in obs_list:
        tcp_to_peg_dist = np.sqrt(np.sum(((obs["extra"]["peg_pose"]-obs["extra"]["tcp_pose"])**2)[:3]))
        peg_to_hole_dist = np.sqrt(np.sum(((obs["extra"]["peg_pose"]-obs["extra"]["tcp_pose"])**2)[:3]))
        z_coord = obs["extra"]["peg_pose"][2]
        peg_z_coord.append(z_coord)
        tcp_to_peg_distances.append(tcp_to_peg_dist)
        peg_to_hole_distances.append(peg_to_hole_dist)
    
    tcp_moved_to_peg = bool((tcp_to_peg_distances[0]/min(tcp_to_peg_distances))>=2.0)
    
    peg_picked_up = bool(max(peg_z_coord)>= 1.1*min(peg_z_coord))

    peg_dropped = bool(peg_picked_up and (peg_z_coord[-1]<1.1*min(peg_z_coord)))
    peg_moved_to_hole = bool((peg_to_hole_distances[0]/min(peg_to_hole_distances))>=2.0)

    peg_half_len = obs_list[0]["extra"]["peg_half_size"][0]
    insertion_attempted = bool(min(peg_to_hole_distances)<= 1.25*peg_half_len)
    
    if not peg_picked_up:
        label = "Peg Not Picked"
        if tcp_moved_to_peg: label+= " | TCP moved to Peg"
        else: label += " | TCP Did NOT Move to Peg"
    else:
        label = "Peg Picked"
        if peg_moved_to_hole:
            label+= " | Peg Moved To Hole"
            if insertion_attempted: label+= " | Insertion Attempted"
            else: " | Insertion Not Attempted"
        else: label+= " | Peg Didn't Move To Hole"

        if peg_dropped: label+= " | Peg Dropped"

    meta = {"TCP-Peg Distance Ratio" : float(tcp_to_peg_distances[0]/min(tcp_to_peg_distances)),
            "Peg Z-Coordinate Ratio" : float(max(peg_z_coord)/min(peg_z_coord)),
            "Final Peg Z-Coordinate Ratio" : float(peg_z_coord[-1]/min(peg_z_coord)),
            "Peg-Hole Distance Ratio" : float(peg_to_hole_distances[0]/min(peg_to_hole_distances)),
            "Insertion Attempted Ratio" : float(min(peg_to_hole_distances)/peg_half_len)}
    
    return label, meta

def pick_cube_failure_bucketing(obs_list : list):
    grasped = []
    obj_goal_pos = []
    tcp_obj_pos = []
    for obs in obs_list:
        grasped.append(obs["extra"]["is_grasped"])
        obj_goal_pos.append(np.expand_dims(obs["extra"]["obj_to_goal_pos"],axis=0))
        tcp_obj_pos.append(np.expand_dims(obs["extra"]["tcp_to_obj_pos"],axis=0))
    
    failed_to_grasp = int(np.sum(np.array(grasped)))<=3
    #print(grasped)

    obj_goal_pos = np.concatenate(obj_goal_pos,axis=0)
    obj_goal_dist = np.linalg.norm(obj_goal_pos,axis=1)

    tcp_obj_pos = np.concatenate(tcp_obj_pos,axis=0)
    tcp_obj_pos = np.linalg.norm(tcp_obj_pos,axis=1)
    #print(obj_goal_dist)
    #print("Closest Ratio:",obj_goal_dist[0]/min(obj_goal_dist))
    #print(obj_goal_pos.shape)
    obj_moved_toward_goal = bool((obj_goal_dist[0]/min(obj_goal_dist))>=2.0)
    tcp_moved_to_obj = bool((tcp_obj_pos[0]/min(tcp_obj_pos))>=2.0)

    last_time_grasped = grasped[-1] == True

    if failed_to_grasp:
        label = "Cube Not Grasped |"
        if tcp_moved_to_obj: label+= " TCP moved towards Cube"
        else: label+= " TCP didn't move to Cube"
    else:
        label = "Cube Grasped |"
        if obj_moved_toward_goal: label+= " Cube moved towards Goal Pos"
        else: label+= " Cube NOT moved towards Goal Pos"

        if not last_time_grasped: label+= " | Cube Slipped"


    
    meta = {"Failed To Grasp" : failed_to_grasp,
    "Object Moved to Goal" : obj_moved_toward_goal,
    "TCP moved to Object" : tcp_moved_to_obj,
    "Grasped at Last Step" : last_time_grasped,
    "Cube-Goal distance ratio" : float(obj_goal_dist[0]/min(obj_goal_dist)),
    "TCP-Cube distance ratio" : float(tcp_obj_pos[0]/min(tcp_obj_pos))}

    return label, meta

eval_failure_bucketing = {
    "PickCube-v1" : {
        "metric_schema" : get_pick_cube_metric_schema,
        "bucketing_function" : pick_cube_failure_bucketing
    },
    "PegInsertionSide-v1" : {
        "metric_schema" : get_peg_insertion_metric_schema,
        "bucketing_function" : peg_insertion_failure_bucketing
    }
}


######### OLD ###########
#def get_metric_schema():
#     return {"Cube Not Grasped | TCP moved towards Cube" : 0,
#      "Cube Not Grasped | TCP didn't move to Cube" : 0,
#      "Cube Grasped | Cube moved towards Goal Pos" : 0,
#      "Cube Grasped | Cube NOT moved towards Goal Pos" : 0,
#      "Cube Grasped | Cube moved towards Goal Pos | Cube Slipped" : 0,
#      "Cube Grasped | Cube NOT moved towards Goal Pos | Cube Slipped" : 0}

# def failure_bucketing(obs_list : list):
#     grasped = []
#     obj_goal_pos = []
#     tcp_obj_pos = []
#     for obs in obs_list:
#         grasped.append(obs["extra"]["is_grasped"])
#         obj_goal_pos.append(np.expand_dims(obs["extra"]["obj_to_goal_pos"],axis=0))
#         tcp_obj_pos.append(np.expand_dims(obs["extra"]["tcp_to_obj_pos"],axis=0))
    
#     failed_to_grasp = int(np.sum(np.array(grasped)))<=3
#     #print(grasped)

#     obj_goal_pos = np.concatenate(obj_goal_pos,axis=0)
#     obj_goal_dist = np.linalg.norm(obj_goal_pos,axis=1)

#     tcp_obj_pos = np.concatenate(tcp_obj_pos,axis=0)
#     tcp_obj_pos = np.linalg.norm(tcp_obj_pos,axis=1)
#     #print(obj_goal_dist)
#     #print("Closest Ratio:",obj_goal_dist[0]/min(obj_goal_dist))
#     #print(obj_goal_pos.shape)
#     obj_moved_toward_goal = bool((obj_goal_dist[0]/min(obj_goal_dist))>=2.0)
#     tcp_moved_to_obj = bool((tcp_obj_pos[0]/min(tcp_obj_pos))>=2.0)

#     last_time_grasped = grasped[-1] == True

#     if failed_to_grasp:
#         label = "Cube Not Grasped |"
#         if tcp_moved_to_obj: label+= " TCP moved towards Cube"
#         else: label+= " TCP didn't move to Cube"
#     else:
#         label = "Cube Grasped |"
#         if obj_moved_toward_goal: label+= " Cube moved towards Goal Pos"
#         else: label+= " Cube NOT moved towards Goal Pos"

#         if not last_time_grasped: label+= " | Cube Slipped"


    
#     meta = {"Failed To Grasp" : failed_to_grasp,
#     "Object Moved to Goal" : obj_moved_toward_goal,
#     "TCP moved to Object" : tcp_moved_to_obj,
#     "Grasped at Last Step" : last_time_grasped,
#     "Cube-Goal distance ratio" : float(obj_goal_dist[0]/min(obj_goal_dist)),
#     "TCP-Cube distance ratio" : float(tcp_obj_pos[0]/min(tcp_obj_pos))}

#     return label, meta