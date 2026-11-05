from popkin.population import StellarPopulationModel


population = StellarPopulationModel(imf="kroupa2002")
result = population.average_system_mass()
print(result)
