#pragma once
#include "heat/solver.hpp"
#include "interpolate.hpp"
#include "monte_carlo/monte_carlo.hpp"
#include "monte_carlo/rate.hpp"
#include "params.hpp"
#include "poisson/solver.hpp"
#include "printer.hpp"

#include <esl/dense.hpp>
#include <esl/io/matfile_writer.hpp>
#include <esf/mesh/mesh2.hpp>
#include <esu/phys.hpp>
#include <esu/numeric.hpp>

#include <cassert>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>

class Simulator
{
public:
	Simulator() : mc_(Rate{mc_temp_, mc_potential_})
	{}

	void run(int /* argc */, const char** /* argv */)
	{
		using namespace esu::au::literals;

		// Step 1
		init();

		Heat_solver heat_solver{heat_mesh_, heat_tags_, core_heat_};
		heat_solver.init();

		Poisson_solver poisson_solver{poisson_mesh_, poisson_tags_, core_potential_};
		poisson_solver.init();

		// Pulse IV waveform segments: {v_start, v_end, duration}
		// Each segment is a linear ramp or hold; voltage_at(t) interpolates linearly.
		struct PulseSegment
		{
			double v_start, v_end, duration;
			double voltage_at(double t) const
			{
				if (duration <= 0)
					return v_end;
				return v_start + std::clamp(t / duration, 0.0, 1.0) * (v_end - v_start);
			}
		};

		const auto Vs  = params::set_voltage;
		const auto Vr  = params::reset_voltage;
		const auto Vrd = params::read_voltage;
		const auto rr  = params::pulse_ramp_rate;
		const auto ts  = params::set_duration;
		const auto tr  = params::reset_duration;
		const auto trd = params::read_duration;

		// Minimum segment duration: at least one MC step so no segment is skipped.
		// Needed when ramp_rate is high and V_read is small (Vrd/rr < max_step_duration).
		const auto min_dur = params::max_step_duration;
		const auto ramp = [&](double dV) { return std::max(std::abs(dV) / rr, min_dur); };

		// SET → READ → RESET → READ cycle (12 segments, indices 0–11)
		const std::vector<PulseSegment> pulse_segs = {
			{0,   Vs,  ramp(Vs)},   // 0: ramp up   to V_set
			{Vs,  Vs,  ts},         // 1: hold      V_set (SET pulse)
			{Vs,  0,   ramp(Vs)},   // 2: ramp down to 0
			{0,   Vrd, ramp(Vrd)},  // 3: ramp up   to V_read
			{Vrd, Vrd, trd},        // 4: hold      V_read (read after SET)
			{Vrd, 0,   ramp(Vrd)},  // 5: ramp down to 0
			{0,   Vr,  ramp(Vr)},   // 6: ramp down to V_reset (negative)
			{Vr,  Vr,  tr},         // 7: hold      V_reset (RESET pulse)
			{Vr,  0,   ramp(Vr)},   // 8: ramp back to 0
			{0,   Vrd, ramp(Vrd)},  // 9: ramp up   to V_read
			{Vrd, Vrd, trd},        // 10: hold     V_read (read after RESET)
			{Vrd, 0,   ramp(Vrd)},  // 11: ramp down to 0
		};

		// Step 2
		double external_bias = 0;
		double lim_resistance = 0;
		double time = 0;

		std::size_t pulse_seg_idx = 0;
		double      pulse_elapsed = 0;

		std::vector<unsigned int> filament_shape(grid_size_z_);
		std::vector<double> biases, currents, time_steps, seg_indices;

		Printer printer{std::cout};

		bias_ = external_bias;
		for (unsigned int i = 0; ; ++i)
		{
			if (i % 20 == 0)
				printer.header();

			printer(i + 1, 1, 5);
			printer(time, 1e-3_sec);

			// Step 3
			compute_filament_shape(filament_shape);
			unsigned int filament_volume = 0;
			for (auto r : filament_shape)
				filament_volume += r * r;

			// Step 4
			compute_potential_and_heat(filament_shape);
			const auto current = bias_ / resistance_;

			printer(filament_volume);
			printer(external_bias, 1_volt);
			printer(bias_, 1_volt);
			printer(current, 1e-6_amp);
			printer(resistance_, 1e3_ohm);
			printer(lim_resistance, 1e3_ohm);

			// Step 5
			heat_solver.solve();
			interpolate(heat_solver.solution_view(), mc_temp_);

			poisson_solver.solve();
			interpolate(poisson_solver.solution_view(), mc_potential_);

			// Step 6
			double time_step = params::max_step_duration;
			double est_step_duration = mc_.estimate_step_duration();
			printer(est_step_duration, 1e-6_sec, 13);

			if (est_step_duration < time_step)
			{
				// Step 7
				const auto mc_res = mc_.run(params::steps_per_round, time_step);
				time_step = mc_res.second;
				printer(mc_res.first);
			}
			else
				printer(0);

			printer(mc_.grid().n_occupied());
			printer.endl();

			{
				biases.push_back(esu::au::to_volt(bias_));
				currents.push_back(esu::au::to_amp(current) / 1e-6);
				time_steps.push_back(time_step);
				seg_indices.push_back(static_cast<double>(pulse_seg_idx));

				esl::Matfile_writer mw("mat/iv.mat");
				mw.write("v", biases);
				mw.write("i", currents);
				mw.write("t", time_steps);
				mw.write("seg", seg_indices);

				auto name = std::to_string(i);
				if (name.length() < 3)
					name.insert(0, 3 - name.length(), '0');

				mc_.write("mat/m" + name + ".mat");
				poisson_solver.write("mat/p" + name + ".mat");
				heat_solver.write("mat/h" + name + ".mat");
			}

			// Step 8: advance pulse state machine
			pulse_elapsed += time_step;
			while (pulse_seg_idx < pulse_segs.size() &&
			       pulse_elapsed >= pulse_segs[pulse_seg_idx].duration)
			{
				pulse_elapsed -= pulse_segs[pulse_seg_idx].duration;
				++pulse_seg_idx;
			}

			if (pulse_seg_idx >= pulse_segs.size())
				break;

			external_bias = pulse_segs[pulse_seg_idx].voltage_at(pulse_elapsed);
			lim_resistance = limiting_resistance(external_bias);
			bias_ = external_bias - lim_resistance * current;

			time += time_step;
		}
	}

private:
	void init_meshes(const char* mesh_file);
	void init_metallic_regions();
	void init_monte_carlo();

	void init();

	void compute_filament_shape(std::vector<unsigned int>&) const;
	void compute_potential_and_heat(const std::vector<unsigned int>& filament_shape);

	double limiting_resistance(double external_bias) const
	{
		const auto resistance = std::abs(external_bias) / params::max_current - resistance_;
		return std::max(0., resistance);
	}

private:
	esf::Mesh<2> poisson_mesh_;
	std::vector<unsigned int> poisson_tags_;

	esf::Mesh<2> heat_mesh_;
	std::vector<unsigned int> heat_tags_;

	double bias_;
	double resistance_;

	std::vector<double> core_potential_;
	std::vector<double> core_heat_;

	double system_radius_;
	double system_height_;

	unsigned int grid_center_xy_;
	unsigned int grid_size_xy_;
	unsigned int grid_size_z_;

	Tensor<double> mc_temp_;
	Tensor<double> mc_potential_;

	Monte_carlo mc_;
	std::vector<bool> metallic_regions_;
};
