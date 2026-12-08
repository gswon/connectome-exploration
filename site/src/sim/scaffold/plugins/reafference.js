// Attenuate self-generated foot contact during a step.
export function create() {
  return {
    id: 'reafference',
    defaultOn: true,
    params: { reafference: 0.85 },
    cancel(burst, stepping) {
      return burst * (1 - this.params.reafference * stepping);
    },
  };
}
