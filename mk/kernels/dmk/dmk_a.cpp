// mk41 decode megakernel, role A (stage k01_census_sim). One source per role so the JIT cache names the role;
// the body is dmk_main.hpp (role A section), compiled for BRISC, NCRISC and (roles with TRISC work) the 3 TRISCs.
#define MK_ROLE_ID 1
#include "dmk_main.hpp"
