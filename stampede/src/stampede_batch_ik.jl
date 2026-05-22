#!/usr/bin/env julia

println("Julia JIT compilation...")

path_to_src = @__DIR__

include(joinpath(path_to_src, "Stampede", "Utils_Julia", "relaxed_ik_utils.jl"))
include(joinpath(path_to_src, "Stampede", "Utils_Julia", "ik_task.jl"))
include(joinpath(path_to_src, "Stampede", "stampede2.jl"))

function parse_cli_args(args)
    parsed = Dict{String, String}()
    i = 1
    while i <= length(args)
        key = args[i]
        if startswith(key, "--")
            name = key[3:end]
            if i == length(args) || startswith(args[i + 1], "--")
                parsed[name] = "true"
                i += 1
            else
                parsed[name] = args[i + 1]
                i += 2
            end
        else
            i += 1
        end
    end
    return parsed
end

function required_arg(parsed, name)
    if !haskey(parsed, name) || strip(parsed[name]) == ""
        error("missing required argument --$name")
    end
    return parsed[name]
end

function bool_arg(parsed, name; default=false)
    value = lowercase(strip(get(parsed, name, string(default))))
    return value in ["1", "true", "yes", "y", "on"]
end

function clean_csv_field(value)
    text = string(value)
    text = replace(text, "\n" => " ")
    text = replace(text, "\r" => " ")
    text = replace(text, "," => " ")
    return text
end

function read_motion_file(path; scaling_factor=1.0)
    pos_goals = []
    quat_goals = []
    open(path, "r") do handle
        for raw_line in eachline(handle)
            line = strip(raw_line)
            if line == "" || startswith(line, "#")
                continue
            end
            line_split = split(line, ";")
            if length(line_split) < 3
                error("invalid motion line in $path: $line")
            end

            pos_arr = split(line_split[2], ",")
            quat_arr = split(line_split[3], ",")
            if length(pos_arr) != 3 || length(quat_arr) != 4
                error("invalid pose fields in $path: $line")
            end

            pos = scaling_factor * SVector(
                parse(Float64, strip(pos_arr[1])),
                parse(Float64, strip(pos_arr[2])),
                parse(Float64, strip(pos_arr[3])),
            )
            quat = Quat(
                parse(Float64, strip(quat_arr[1])),
                parse(Float64, strip(quat_arr[2])),
                parse(Float64, strip(quat_arr[3])),
                parse(Float64, strip(quat_arr[4])),
            )
            push!(pos_goals, pos)
            push!(quat_goals, quat)
        end
    end
    return pos_goals, quat_goals
end

function count_motion_points(path)
    count = 0
    open(path, "r") do handle
        for raw_line in eachline(handle)
            line = strip(raw_line)
            if line != "" && !startswith(line, "#")
                count += 1
            end
        end
    end
    return count
end

function convert_absolute_goals_to_stampede_relative(pos_goals, quat_goals, relaxedIK)
    init_pos = relaxedIK.relaxedIK_vars.init_ee_positions[1]
    rel_pos_goals = []
    for p in pos_goals
        push!(
            rel_pos_goals,
            SVector(p[1] - init_pos[1], p[2] - init_pos[2], p[3] - init_pos[3]),
        )
    end

    init_quat = nothing
    try
        init_quat = relaxedIK.relaxedIK_vars.init_ee_quats[1]
    catch
        init_quat = nothing
    end

    if init_quat === nothing
        return rel_pos_goals, quat_goals
    end

    rel_quat_goals = []
    for q in quat_goals
        push!(rel_quat_goals, inv(init_quat) * q)
    end
    return rel_pos_goals, rel_quat_goals
end

function maybe_convert_pose_reference(pos_goals, quat_goals, relaxedIK, pose_reference)
    mode = lowercase(strip(pose_reference))
    if mode == "relative"
        return pos_goals, quat_goals
    elseif mode == "absolute"
        return convert_absolute_goals_to_stampede_relative(pos_goals, quat_goals, relaxedIK)
    else
        error("--pose-reference must be 'relative' or 'absolute', got '$pose_reference'")
    end
end

function read_manifest(path)
    rows = []
    manifest_dir = dirname(abspath(path))
    open(path, "r") do handle
        for raw_line in eachline(handle)
            line = strip(raw_line)
            if line == "" || startswith(line, "#") || startswith(line, "sample_index")
                continue
            end
            cols = split(line, '\t')
            if length(cols) < 3
                error("invalid manifest row: $line")
            end
            motion_file = strip(cols[3])
            if !isabspath(motion_file)
                motion_file = joinpath(manifest_dir, motion_file)
            end
            push!(rows, (parse(Int64, strip(cols[1])), parse(Int64, strip(cols[2])), motion_file))
        end
    end
    return rows
end

function format_joint_positions(q)
    return join([string(Float64(v)) for v in q], " ")
end

function write_failed_sample_rows(
    io,
    sample_index,
    sample_id,
    num_points,
    note,
)
    for point_idx = 1:num_points
        println(
            io,
            "$(sample_id),$(sample_index),$(point_idx),failed,0.0,0.0,,false,0,$(clean_csv_field(note))",
        )
    end
end

function write_sample_rows(
    io,
    sample_index,
    sample_id,
    num_points,
    traj,
    layer_times,
    layer_status,
    solved_all,
    last_solved_layer,
)
    for point_idx = 1:num_points
        status = point_idx <= length(layer_status) ? layer_status[point_idx] : "skipped"
        if status == "pending"
            status = "skipped"
        end
        if point_idx <= length(traj) && status == "ok"
            joints = format_joint_positions(traj[point_idx])
        else
            joints = ""
            if status == "ok"
                status = "failed"
            end
        end

        layer_time = point_idx <= length(layer_times) ? layer_times[point_idx] : 0.0
        note = status == "ok" ? "" : "stampede layer status: $status"
        println(
            io,
            "$(sample_id),$(sample_index),$(point_idx),$(status),$(layer_time),$(layer_time),$(joints),$(solved_all),$(last_solved_layer),$(clean_csv_field(note))",
        )
    end
end

function main()
    parsed = parse_cli_args(ARGS)

    manifest_path = abspath(required_arg(parsed, "manifest"))
    output_path = abspath(required_arg(parsed, "output"))
    robot_info_file = required_arg(parsed, "robot-info-file")
    relaxedik_path = strip(get(parsed, "relaxedik-src", ""))
    if relaxedik_path == ""
        relaxedik_path = get_relaxedik_path(path_to_src)
    end

    duration = parse(Float64, get(parsed, "duration", "15.0"))
    max_stay_idx = parse(Int64, get(parsed, "max-stay-idx", "7"))
    pos_tol = parse(Float64, get(parsed, "pos-tol", "0.0001"))
    rot_tol = parse(Float64, get(parsed, "rot-tol", "0.0001"))
    scaling_factor = parse(Float64, get(parsed, "scaling-factor", "1.0"))
    pose_reference = get(parsed, "pose-reference", "relative")
    fail_fast = bool_arg(parsed, "fail-fast", default=false)

    include(joinpath(relaxedik_path, "RelaxedIK", "relaxedIK.jl"))
    include(joinpath(relaxedik_path, "RelaxedIK", "Utils_Julia", "joint_utils.jl"))

    println("loading robot info: $robot_info_file")
    relaxedIK = get_standard(relaxedik_path, robot_info_file)
    baseIK = get_base_ik(relaxedik_path, robot_info_file)

    rows = read_manifest(manifest_path)
    mkpath(dirname(output_path))

    open(output_path, "w") do io
        println(
            io,
            "sample_id,sample_index,task_point_index,ik_status,ik_time_s,calculation_time_s,joint_positions,stampede_solved_all,stampede_last_solved_layer,note",
        )
        for (sample_index, sample_id, motion_file) in rows
            println("stampede sample $(sample_index + 1): $motion_file")
            num_points = count_motion_points(motion_file)
            try
                pos_goals, quat_goals = read_motion_file(motion_file, scaling_factor=scaling_factor)
                pos_goals, quat_goals = maybe_convert_pose_reference(
                    pos_goals,
                    quat_goals,
                    relaxedIK,
                    pose_reference,
                )
                stampede = StampedeObj(
                    relaxedIK,
                    baseIK,
                    pos_goals,
                    quat_goals,
                    duration,
                    pos_tol=pos_tol,
                    rot_tol=rot_tol,
                )
                traj, layer_times, layer_status, solved_all, last_solved_layer = solve_with_timing(
                    stampede,
                    max_stay_idx=max_stay_idx,
                )
                write_sample_rows(
                    io,
                    sample_index,
                    sample_id,
                    num_points,
                    traj,
                    layer_times,
                    layer_status,
                    solved_all,
                    last_solved_layer,
                )
                flush(io)
            catch exc
                note = sprint(showerror, exc)
                write_failed_sample_rows(io, sample_index, sample_id, num_points, note)
                flush(io)
                if fail_fast
                    rethrow(exc)
                end
            end
        end
    end
    println("wrote Stampede IK CSV: $output_path")
end

main()
