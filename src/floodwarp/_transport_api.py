"""Lazy transport conveniences shared by native FV1 and FV2 hydraulics."""


class NativeTransportAPI:
    """Native consumers and shared accepted-water transactions.

    Keep native forcing scheduling at the caller or Model level. Saved receipts
    can drive offline consumers. Use ``create_transport_transaction`` to advance
    several live consumers from one water step with complete joint rollback.
    """

    def create_transport_transaction(
        self, *, solute=None, particles=None, random_walk=None, sediment=None,
        device_resident=None,
    ):
        """Bind explicit consumers to one native water-step transaction.

        Consumers must be initialised at this solver's current clock. Each
        transaction advance commits every selected consumer or restores all
        their state, including random-walk counters and sediment bed stock.
        """
        from floodwarp.transport import create_transport_transaction

        return create_transport_transaction(
            self, solute=solute, particles=particles,
            random_walk=random_walk, sediment=sediment,
            device_resident=device_resident,
        )

    def create_solute_transport(self, initial_concentration=0.0, **options):
        """Initialise a matching solute state at the native clock.

        :param initial_concentration: Initial aqueous concentration.
        :param options: Options for floodwarp.transport.create_solute_transport.
        """
        from floodwarp.transport import create_solute_transport

        return create_solute_transport(self, initial_concentration, **options)

    def advance_transport(self, transport, **options):
        """Commit one live hydraulic and solute step, or restore both.

        :param transport: Initialised matching TransientTransportSolver.
        :param options: Options for floodwarp.transport.advance_floodwarp_step.
        """
        from floodwarp.transport import advance_floodwarp_step

        return advance_floodwarp_step(self, transport, **options)

    def create_particle_tracker(self, positions, **options):
        """Release ordinary advective markers at the native clock.

        :param positions: Physical xy or xyz release coordinates.
        :param options: Options for floodwarp.particles.create_particle_tracker.
        """
        from floodwarp.particles import create_particle_tracker

        return create_particle_tracker(self, positions, **options)

    def advance_particles(self, tracker, **options):
        """Commit one live hydraulic and forward-marker step together.

        :param tracker: Initialised matching forward ParticleTracker.
        :param options: Options for floodwarp.particles.advance_floodwarp_particles.
        """
        from floodwarp.particles import advance_floodwarp_particles

        return advance_floodwarp_particles(self, tracker, **options)

    def create_random_walk(self, positions, masses, **options):
        """Release mass-carrying random-walk parcels at the native clock.

        :param positions: Physical xy or xyz release coordinates.
        :param masses: Nonnegative parcel masses.
        :param options: Options for floodwarp.random_walk.create_random_walk.
        """
        from floodwarp.random_walk import create_random_walk

        return create_random_walk(self, positions, masses, **options)

    def advance_random_walk(self, walk, **options):
        """Commit one live hydraulic and random-walk step together.

        :param walk: Initialised matching RandomWalkTransportSolver.
        :param options: Options for floodwarp.random_walk.advance_floodwarp_random_walk.
        """
        from floodwarp.random_walk import advance_floodwarp_random_walk

        return advance_floodwarp_random_walk(self, walk, **options)

    def create_sediment_transport(self, initial_concentration=0.0, **options):
        """Initialise suspended concentration and finite bed stock.

        :param initial_concentration: Initial suspended concentration, kg/m3.
        :param options: Options for floodwarp.sediment.create_sediment_transport.
        """
        from floodwarp.sediment import create_sediment_transport

        return create_sediment_transport(self, initial_concentration, **options)

    def advance_sediment(self, sediment, **options):
        """Commit one live hydraulic and sediment step together.

        :param sediment: Initialised matching SedimentTransportSolver.
        :param options: Options for floodwarp.sediment.advance_floodwarp_sediment_step.
        """
        from floodwarp.sediment import advance_floodwarp_sediment_step

        return advance_floodwarp_sediment_step(self, sediment, **options)
